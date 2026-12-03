"""Measure the full uninterrupted lifecycle of the Phase 182 transition."""
from contextlib import ExitStack
import gc
import hashlib
from itertools import accumulate
import json
from pathlib import Path
from statistics import median, quantiles
import sys
import time
from unittest.mock import patch

from phase138_checkpoint import hash_inventory
from phase140_gpu_lease import require_inherited_lease
from phase147_evidence import indexed, parity
from qualification_common import (HERE, ROOT, command, digest, invariants, inventory,
                                  memory_pressure_gate, metadata, write_report)
from run_phase164_dense import launch, memory, parser, release_api, render_frame, scene, trace
from run_phase166_168_workloads import sorter_module
from run_phase181_matched_capacity import CEILING, stable_gate, verify
from run_phase182_capacity_preflight import MODES, jobs as transition_jobs
import run_phase140_143 as harness


CHECKPOINTS = (1, 5, 10, 25, 50, 100)
LABELS = tuple(f"dense_{index:03d}" for index in range(1, CHECKPOINTS[-1]+1))
PREFLIGHT_SHA = "4b9e43ebb5ccbec17ede2d0dba3afdebacd298b88a40150664cfaa0df2008443"
DEPENDENCIES = "c4ed4b3acba61a083a5a23fbd9388f1ccbdd44579c7b951506393115f4e730fa"
SOURCES = (
    "bench_phase49_breakdown.py", "run_phase164_dense.py", "run_phase166_168_workloads.py",
    "phase166_scene_inputs.py", "phase182_capacity_preflight.py", "run_phase181_matched_capacity.py",
    "run_phase182_capacity_preflight.py", "qualification_evidence/phase171_180/phase171_history_1.json",
)


def jobs(phase):
    return [
        dict(job, kind="lifecycle", frames=len(LABELS), camera="qhd_3_fixed",
             cache_limit_bytes=6*2**30, observation_limit_bytes=13*2**30)
        for job in transition_jobs(phase)
    ]


def scene_hash(np, gaussians):
    checksum = hashlib.sha256()
    for field in ("means", "scales", "quaternions", "opacities", "sh_coeffs"):
        values = np.asarray(getattr(gaussians, field))
        checksum.update(repr((field, values.shape, values.dtype.str)).encode())
        checksum.update(memoryview(np.ascontiguousarray(values)).cast("B"))
    return checksum.hexdigest()


def worker(args):
    require_inherited_lease()
    sys.path.insert(0, str(ROOT))
    import mlx.core as mx
    import numpy as np
    from mlx_gs.core.gaussians import Gaussians
    from mlx_gs.renderer.experimental_m4 import ExperimentalM4Renderer
    from phase182_capacity_preflight import PreflightM4Renderer
    from bench_phase49_breakdown import camera

    job = json.loads(args.worker)
    if job not in jobs("183") or hash_inventory(inventory()) != DEPENDENCIES:
        raise ValueError("Unexpected workload or pinned dependency inventory")
    thermal = [command(["pmset", "-g", "therm"])[1].strip()]
    mx.set_cache_limit(job["cache_limit_bytes"])
    started = time.perf_counter()
    base = scene(mx, np, Gaussians, job["seed"], 700000)
    dense = Gaussians(means=base.means*mx.array([.78, .78, 1.]),
                      scales=base.scales+np.log(1.14), quaternions=base.quaternions,
                      opacities=base.opacities, sh_coeffs=base.sh_coeffs)
    mx.eval(dense.means, dense.scales)
    scene_ms = (time.perf_counter()-started)*1000
    scene_identity = {"moderate": scene_hash(np, base), "dense": scene_hash(np, dense)}
    if job["mode"] == "release":
        factory = release_api().PersistentCppCompatRenderer
    elif job["mode"] == "phase155":
        def factory(data):
            return ExperimentalM4Renderer(data, supported_device=True)
    else:
        def factory(data):
            return PreflightM4Renderer(data, supported_device=True)
    started = time.perf_counter()
    engine = factory(base)
    init_ms = (time.perf_counter()-started)*1000
    history = [render_frame(mx, np, engine, camera(2560, 1440, 3+i//2),
                            f"moderate_{i}", hash_rgb=False) for i in range(5)]
    started = time.perf_counter()
    engine.update(dense)
    update_ms = (time.perf_counter()-started)*1000
    if engine._renderer._capacity != job["prior"]:
        raise ValueError("Inherited reserve differs from verified Phase 182 path")
    del base
    gc.collect()
    transition_memory = memory(mx)
    frames = []
    pressure = {}
    view = camera(2560, 1440, 3)
    module = sorter_module(engine)
    started = time.perf_counter()
    for i, tag in enumerate(LABELS, 1):
        routes = []
        with ExitStack() as stack:
            trace(module, stack, routes)
            row = render_frame(mx, np, engine, view, tag)
        frames.append(dict(row, routes=routes, preflight=getattr(engine, "last_preflight", None),
                           elapsed_ms=(time.perf_counter()-started)*1000))
        if i in (25, 50, 100):
            pressure[str(i)] = memory_pressure_gate()
            print("LIFECYCLE", i, frames[-1]["elapsed_ms"],
                  frames[-1]["memory"], flush=True)
    thermal.append(command(["pmset", "-g", "therm"])[1].strip())
    write_report(args.out, dict(
        status="PASS", job=job, invariants=invariants(), runtime=metadata(),
        dependency_inventory_sha=DEPENDENCIES, camera_source_sha=digest(HERE/"bench_phase49_breakdown.py"),
        scene_identity=scene_identity, history=history, frames=frames,
        transition_memory=transition_memory, scene_ms=scene_ms, init_ms=init_ms, update_ms=update_ms,
        output_checksums={f["tag"]:f["rgb"] for f in frames}, thermal=thermal,
        system_free_pct=pressure, gpu_ceiling=CEILING,
    ))
    return 0


def series(row):
    wall = [frame["wall_ms"] for frame in row["frames"]]
    cumulative = list(accumulate(wall))
    elapsed = [frame["elapsed_ms"] for frame in row["frames"]]
    setup = row["scene_ms"]+row["init_ms"]+row["update_ms"]
    setup += sum(frame["wall_ms"] for frame in row["history"])
    return wall, cumulative, elapsed, setup


def comparison(candidate, baseline):
    _, left, left_elapsed, left_setup = series(candidate)
    _, right, right_elapsed, right_setup = series(baseline)
    delta = [a-b for a,b in zip(left,right)]
    return dict(
        render_ms={str(i):delta[i-1] for i in CHECKPOINTS},
        elapsed_ms={str(i):left_elapsed[i-1]-right_elapsed[i-1] for i in CHECKPOINTS},
        with_setup_ms={str(i):delta[i-1]+left_setup-right_setup for i in CHECKPOINTS},
        crossover=[dict(frame=i, favorable=current<0) for i,(previous,current) in
                   enumerate(zip(delta,delta[1:]),2) if (previous<0)!=(current<0)],
    )


def summarize(rows, phase):
    verified = list(indexed(rows, jobs(phase)).values())
    matrix = []
    for block in range(4):
        modes = {r["job"]["mode"]:r for r in verified if r["job"]["block"]==block}
        summary = {}
        for mode in MODES:
            row = modes[mode]
            job = row["job"]
            reference = modes["phase155"]
            parity(reference["output_checksums"], row["output_checksums"], LABELS)
            if (reference["scene_identity"] != row["scene_identity"]
                    or row["camera_source_sha"] != digest(HERE/"bench_phase49_breakdown.py")
                    or row["dependency_inventory_sha"] != DEPENDENCIES
                    or list(row["system_free_pct"]) != ["25", "50", "100"]
                    or min(row["system_free_pct"].values()) < 20
                    or row["transition_memory"]["cache"] <= 0
                    or tuple(f["tag"] for f in row["frames"]) != LABELS):
                raise ValueError(f"Lifecycle identity or resource mismatch for {block}/{mode}")
            for i,frame in enumerate(row["frames"]):
                slots = [job["target"]]
                if i == 0 and mode != "preflight":
                    slots.insert(0, job["prior"])
                observed = frame["preflight"]
                if ([r["slots"] for r in frame["routes"]] != slots
                        or any(r["route"]!="radix4" for r in frame["routes"])
                        or frame["counts"]["active"] != job["active"]
                        or frame["counts"]["sorted"] != job["target"]
                        or frame["rgb"] != row["output_checksums"][frame["tag"]]
                        or bool(observed) != (mode=="preflight" and i==0)):
                    raise ValueError(f"Route, counts or RGB mismatch for {block}/{mode}/{i+1}")
                if observed and (observed["active"], observed["before"], observed["after"]) != (
                    job["active"], job["prior"], job["target"]
                ):
                    raise ValueError(f"Unexpected first-frame preflight for {block}/{mode}")
            times, cumulative, elapsed, setup = series(row)
            summary[mode] = dict(
                first_ms=times[0], warm_median_ms=median(times[1:]),
                warm_p95_ms=quantiles(times[1:], n=20, method="inclusive")[-1],
                first_ten_warm_ms=median(times[1:11]), last_ten_ms=median(times[-10:]),
                rolling_ten_ms=[median(times[i-10:i]) for i in range(11,len(times)+1)],
                peak=max(f["memory"]["peak"] for f in row["frames"]),
                final_memory=row["frames"][-1]["memory"], transition_memory=row["transition_memory"],
                init_ms=row["init_ms"], scene_ms=row["scene_ms"], update_ms=row["update_ms"],
                preflight=row["frames"][0]["preflight"], setup_ms=setup,
                render_ms={str(i):cumulative[i-1] for i in CHECKPOINTS},
                elapsed_ms={str(i):elapsed[i-1] for i in CHECKPOINTS},
            )
        matrix.append(dict(block=block, seed=job["seed"], target=job["target"], absolute=summary,
                           paired={mode:comparison(modes["preflight"], modes[mode])
                                   for mode in ("phase155","release")}))
    return matrix


if __name__ == "__main__":
    args = parser().parse_args()
    if args.worker:
        sys.exit(worker(args))
    if digest(HERE/"phase182_capacity_preflight.py") != PREFLIGHT_SHA:
        raise ValueError("Frozen Phase 182 candidate differs")
    with patch.object(harness,"stable_gpu_gate",stable_gate), patch.object(harness,"verify",verify):
        sys.exit(launch(args, "183", Path(__file__).name, jobs, summarize, SOURCES))
