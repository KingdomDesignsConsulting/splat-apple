"""Replay reconstructed scenes through normal replacement and moving camera paths."""
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
from statistics import median
import sys
from time import perf_counter
from unittest.mock import patch

from phase138_checkpoint import hash_inventory
from phase140_gpu_lease import require_inherited_lease
from phase147_evidence import indexed, parity
from phase166_scene_inputs import MANIFEST, load_manifest, read_scene, view
from qualification_common import HERE, ROOT, command, digest, invariants, inventory, metadata, write_report
from run_phase164_dense import launch, memory, parser, release_api, render_frame, trace
from run_phase166_168_workloads import sorter_module
from run_phase181_matched_capacity import CEILING, stable_gate, verify
from run_phase183_preflight_lifecycle import DEPENDENCIES, PREFLIGHT_SHA
import run_phase140_143 as harness


MODES = ("release","phase155","preflight")
ORDERS = (MODES, MODES[::-1])
SIZE_CYCLE = ((2560,1440), (2560,1440), (1920,1080), (2560,1440), (960,540), (2560,1440))
SCENES = ("fern","bonsai")


def replay(block):
    config = load_manifest()
    order = SCENES if block==0 else SCENES[::-1]
    return [
        dict(tag=f"{segment}_{name}_{camera_id}_{w}x{h}", scene=name,
             camera=camera_id, resolution=[w,h], replacement=i==0)
        for segment, name in enumerate(order*2)
        for i, (camera_id,(w,h)) in enumerate(zip(config[name]["trajectory"], SIZE_CYCLE))
    ]


def jobs(_):
    return [
        dict(kind="replay", workload="reconstructed", density="mixed", block=block,
             mode=mode, seed=18601+block, gpu_ceiling=CEILING, asset_manifest_sha=digest(MANIFEST),
             replay_sha=hashlib.sha256(json.dumps(replay(block), sort_keys=True).encode()).hexdigest())
        for block, order in enumerate(ORDERS) for mode in order
    ]


def worker(args):
    require_inherited_lease()
    sys.path.insert(0, str(ROOT))
    import mlx.core as mx
    import numpy as np
    from mlx_gs.core.gaussians import Gaussians
    from mlx_gs.renderer.experimental_m4 import ExperimentalM4Renderer
    from phase182_capacity_preflight import PreflightM4Renderer

    job = json.loads(args.worker)
    if job not in jobs("186") or hash_inventory(inventory()) != DEPENDENCIES:
        raise ValueError("Unexpected scene job or pinned dependency inventory")
    mx.set_cache_limit(6*2**30)
    config = load_manifest()
    scene_data = {}
    for name in SCENES:
        arrays, cameras = read_scene(config[name], mx, np)
        scene_data[name] = Gaussians(**arrays), {cam["id"]:cam for cam in cameras}
    mode = job["mode"]
    if mode == "release":
        factory = release_api().PersistentCppCompatRenderer
        options = {}
    else:
        factory = PreflightM4Renderer if mode=="preflight" else ExperimentalM4Renderer
        options = {"supported_device":True}
    engine = None
    frames = []
    frame_work = []

    def observe(native, *parameters):
        frame_work.append(native._capacity if native._frame_duplicate_count is None
                          else max(native._frame_duplicate_count,1))
        return composite(native,*parameters)

    for step in replay(job["block"]):
        name = step["scene"]
        gaussians, cameras = scene_data[name]
        update_ms = None
        if step["replacement"]:
            start = perf_counter()
            if engine is None:
                engine = factory(gaussians, **options)
            else:
                engine.update(gaussians)
            update_ms = (perf_counter()-start)*1000
        native = engine._renderer
        native_type = type(native)
        composite = native_type._composite
        w,h = step["resolution"]
        camera = view(cameras[step["camera"]], config[name], w,h,mx,np)
        frame_work = []
        routes = []
        with ExitStack() as stack:
            stack.enter_context(patch.object(native_type,"_composite",observe))
            trace(sorter_module(engine),stack,routes)
            frame = render_frame(mx,np,engine,camera,step["tag"])
        # The class-level observation runs after the experimental preflight
        # hook and records the selected slots.
        frames.append(dict(frame, step=step, attempts=frame_work, routes=routes,
                           preflight=getattr(engine,"last_preflight",None), update_ms=update_ms))
    write_report(args.out, dict(
        status="PASS", job=job, invariants=invariants(), runtime=metadata(),
        dependency_inventory_sha=DEPENDENCIES, gpu_ceiling=CEILING, frames=frames,
        output_checksums={frame["tag"]:frame["rgb"] for frame in frames},
        final_memory=memory(mx), populations={name:c["gaussians"] for name,c in config.items()},
        thermal=command(["pmset","-g","therm"])[1].strip(),
    ))
    return 0


def summarize(rows, phase):
    output = list(indexed(rows,jobs(phase)).values())
    results = []
    for block in range(len(ORDERS)):
        modes = {r["job"]["mode"]:r for r in output if r["job"]["block"]==block}
        sequence = replay(block)
        baseline = modes["phase155"]
        values = {}
        for mode,row in modes.items():
            parity(baseline["output_checksums"], row["output_checksums"], [step["tag"] for step in sequence])
            if [f["step"] for f in row["frames"]] != sequence:
                raise ValueError("Unexpected replay")
            frames = row["frames"]
            first = [f["wall_ms"] for f in frames if f["step"]["replacement"]]
            warm = [f["wall_ms"] for f in frames if not f["step"]["replacement"]]
            values[mode] = dict(
                cumulative_ms=sum(f["wall_ms"] for f in frames), first_ms=first, warm_median_ms=median(warm),
                retry_frames=[f["tag"] for f in frames if len(f["attempts"]) > 1],
                preflight_frames=[f["tag"] for f in frames if f["preflight"]],
                fit_preflights=[f["tag"] for f in frames if f["preflight"]
                                and f["preflight"]["before"]==f["preflight"]["after"]],
                peak=max(f["memory"]["peak"] for f in frames), final_memory=row["final_memory"],
            )
        results.append(dict(block=block,modes=values))
    return results


if __name__ == "__main__":
    args = parser().parse_args()
    if args.worker:
        sys.exit(worker(args))
    if digest(HERE/"phase182_capacity_preflight.py") != PREFLIGHT_SHA:
        raise ValueError("Frozen Phase 182 candidate differs")
    with patch.object(harness,"stable_gpu_gate",stable_gate), patch.object(harness,"verify",verify):
        sys.exit(launch(args,"186",Path(__file__).name,jobs,summarize,
                        ("phase166_scene_inputs.py","phase166_scene_manifest.json","phase182_capacity_preflight.py",
                         "run_phase181_matched_capacity.py","run_phase183_preflight_lifecycle.py",
                         "run_phase164_dense.py","run_phase166_168_workloads.py")))
