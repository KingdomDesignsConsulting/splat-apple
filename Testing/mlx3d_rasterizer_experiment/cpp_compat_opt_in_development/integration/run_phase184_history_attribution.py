"""Test the effect of geometry synchronization and count reduction at matched reserve."""
from contextlib import ExitStack
import gc
import json
from pathlib import Path
from statistics import median
import sys
from unittest.mock import patch

from phase138_checkpoint import hash_inventory
from phase140_gpu_lease import require_inherited_lease
from phase147_evidence import indexed, parity
from qualification_common import (HERE, ROOT, command, digest, invariants, inventory,
                                  memory_pressure_gate, metadata, write_report)
from run_phase164_dense import launch, memory, parser, render_frame, scene, trace
from run_phase166_168_workloads import sorter_module
from run_phase181_matched_capacity import CEILING, stable_gate, verify
from run_phase183_preflight_lifecycle import (DEPENDENCIES, PREFLIGHT_SHA, SOURCES,
                                              jobs as lifecycle_jobs, scene_hash)
import run_phase140_143 as harness


ORDERS = (
    ("preflight", "sync_counts", "lazy_counts"),
    ("sync_counts", "lazy_counts", "preflight"),
    ("lazy_counts", "preflight", "sync_counts"),
    ("lazy_counts", "sync_counts", "preflight"),
)
LABELS = tuple(f"dense_{i:03d}" for i in range(1, 26))


def jobs(_):
    controls = [j for j in lifecycle_jobs("183") if j["mode"] == "preflight"]
    return [dict(j, kind="history", frames=len(LABELS), mode=mode)
            for j in controls for mode in ORDERS[j["block"]]]


def worker(args):
    require_inherited_lease()
    sys.path.insert(0, str(ROOT))
    import mlx.core as mx
    import numpy as np
    from bench_phase49_breakdown import camera
    from mlx_gs.core.gaussians import Gaussians
    from mlx_gs.renderer.experimental_m4 import ExperimentalM4Renderer
    from phase182_capacity_preflight import PreflightM4Renderer

    job = json.loads(args.worker)
    if job not in jobs("184") or hash_inventory(inventory()) != DEPENDENCIES:
        raise ValueError("Unexpected workload or pinned dependency inventory")
    mx.set_cache_limit(job["cache_limit_bytes"])
    base = scene(mx, np, Gaussians, job["seed"], 700000)
    dense = Gaussians(means=base.means*mx.array([.78, .78, 1.]),
                      scales=base.scales+np.log(1.14), quaternions=base.quaternions,
                      opacities=base.opacities, sh_coeffs=base.sh_coeffs)
    mx.eval(dense.means, dense.scales)
    scene_identity = {"moderate": scene_hash(np, base), "dense": scene_hash(np, dense)}
    mode = job["mode"]
    factory = PreflightM4Renderer if mode == "preflight" else ExperimentalM4Renderer
    engine = factory(base, supported_device=True)
    for i in range(5):
        render_frame(mx, np, engine, camera(2560, 1440, 3+i//2), f"moderate_{i}", hash_rgb=False)
    engine.update(dense)
    native = engine._renderer
    if native._capacity != job["prior"]:
        raise ValueError("Matched predecessor failed")
    del base
    gc.collect()
    transition = memory(mx)
    view = camera(2560, 1440, 3)
    module = sorter_module(engine)
    rows = []

    def set_matched_capacity(*inputs):
        counts = inputs[5]
        if mode == "sync_counts":
            mx.eval(counts)
        # Oracle capacities are Phase 181 data for these four exact fixtures only.
        native._capacity = job["target"]
        return composite(*inputs)

    for i, tag in enumerate(LABELS):
        routes = []
        with ExitStack() as stack:
            trace(module, stack, routes)
            if i == 0 and mode != "preflight":
                composite = native._composite
                stack.enter_context(patch.object(native, "_composite", set_matched_capacity))
            row = render_frame(mx, np, engine, view, tag)
        rows.append(dict(row, routes=routes))
    free = memory_pressure_gate()
    write_report(args.out, dict(
        status="PASS", job=job, invariants=invariants(), runtime=metadata(),
        dependency_inventory_sha=DEPENDENCIES, scene_identity=scene_identity,
        camera_source_sha=digest(HERE/"bench_phase49_breakdown.py"), frames=rows,
        transition_memory=transition, system_free_pct=free, gpu_ceiling=CEILING,
        output_checksums={r["tag"]:r["rgb"] for r in rows},
        thermal=command(["pmset", "-g", "therm"])[1].strip(),
    ))
    return 0


def summarize(rows, phase):
    matrix = []
    output = list(indexed(rows, jobs(phase)).values())
    for block, order in enumerate(ORDERS):
        modes = {r["job"]["mode"]:r for r in output if r["job"]["block"] == block}
        reference = modes["preflight"]
        summary = {}
        for mode in order:
            row = modes[mode]
            job = row["job"]
            parity(reference["output_checksums"], row["output_checksums"], LABELS)
            if (row["scene_identity"] != reference["scene_identity"] or row["system_free_pct"] < 20
                    or row["transition_memory"]["cache"] <= 0
                    or tuple(f["tag"] for f in row["frames"]) != LABELS):
                raise ValueError(f"Scene, frame or memory mismatch for {block}/{mode}")
            for f in row["frames"]:
                if ([(r["route"], r["slots"]) for r in f["routes"]] != [("radix4", job["target"])]
                        or f["counts"]["active"] != job["active"] or f["counts"]["sorted"] != job["target"]):
                    raise ValueError(f"Changed renderer work for {block}/{mode}")
            times = [f["wall_ms"] for f in row["frames"]]
            summary[mode] = dict(
                first=times[0], early=median(times[1:11]), late=median(times[-10:]),
                warm=median(times[1:]), total=sum(times), memory=row["frames"][-1]["memory"],
                transition=row["transition_memory"], first_memory=row["frames"][0]["memory"],
            )
        paired = {}
        for x, y in (("preflight","sync_counts"), ("sync_counts","lazy_counts"), ("preflight","lazy_counts")):
            paired[f"{x}_minus_{y}"] = {
                metric:summary[x][metric]-summary[y][metric] for metric in ("first","early","late","warm","total")
            }
        matrix.append(dict(block=block, seed=reference["job"]["seed"], modes=summary, paired=paired))
    return matrix


if __name__ == "__main__":
    args = parser().parse_args()
    if args.worker:
        sys.exit(worker(args))
    if digest(HERE/"phase182_capacity_preflight.py") != PREFLIGHT_SHA:
        raise ValueError("Frozen Phase 182 candidate differs")
    with patch.object(harness, "stable_gpu_gate", stable_gate), patch.object(harness, "verify", verify):
        sys.exit(launch(args, "184", Path(__file__).name, jobs, summarize,
                        (*SOURCES, "run_phase183_preflight_lifecycle.py")))
