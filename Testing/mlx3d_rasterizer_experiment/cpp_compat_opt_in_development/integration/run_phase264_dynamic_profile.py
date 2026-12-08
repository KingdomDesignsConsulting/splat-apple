"""Separate synchronized diagnostics from ordinary SH0 dynamic training timings."""
import json
from pathlib import Path
from statistics import median
import sys
from time import perf_counter
from unittest.mock import patch

from phase138_checkpoint import hash_inventory
from phase140_gpu_lease import require_inherited_lease
from phase147_evidence import indexed
from qualification_common import ROOT, invariants, inventory, metadata, write_report
from run_phase164_dense import memory, parser
from run_phase192_training import digest_arrays
from run_phase200_training import live_guard
from run_phase201_foundation import probe, synthetic
from run_phase231_foundation import campaign, frame_identity, profile, real, scene_job
from run_phase261_integrated import SOURCES, configured_cache


def jobs(stage):
    result = [scene_job(stage, scene, "frozen", block, 4096, 256, 192, 20, 12)
              for block, scene in enumerate(("fern", "bonsai"))]
    for block, (points, width, height, footprint) in enumerate(
        ((4096, 128, 128, .18), (25000, 256, 256, .025)), start=2
    ):
        result.append(dict(stage=stage, kind="synthetic", workload=f"{points}x{width}",
                           density=f"s{footprint}", mode="frozen", block=block, seed=26401+block,
                           n=points, w=width, h=height, steps=12, footprint=footprint, gpu_ceiling=35))
    return result


def timed(fn):
    before = perf_counter()
    result = fn()
    return result, (perf_counter() - before) * 1000


def run_profile(mx, np, job):
    from mlx_gs.training import adaptive_session, differentiable
    from mlx_gs.training.practical_session import PopulationPolicy, PracticalSession

    if job["kind"] == "real":
        if frame_identity(job["workload"], job["views"])[0] != job["asset_sha"]:
            raise ValueError("Scene identity changed")
        params, cameras, targets, _ = real(mx, np, dict(job, mode=job["initializer"]))
    else:
        params, cameras, _, _ = synthetic(mx, np, job)
        targets = [mx.full((job["h"],job["w"],3), .20 + index*.025,dtype=mx.float32)
                   for index in range(len(cameras))]
    order = [i for i in range(len(cameras)) if i % 4 != 3]
    cache = configured_cache()
    policy = PopulationPolicy(interval=6, growth=16, max_points=job["n"]+32)
    session = PracticalSession(params, f"phase264-{job['workload']}", policy, order, job["seed"])
    identity = digest_arrays(np,[*params.values(), *targets])
    steps, events = [], []
    live_guard()
    for _ in range(job["steps"]):
        index = session.next_view()
        result,elapsed = timed(lambda: session.step(targets[index],cameras[index]))
        steps.append(dict(step=session.steps,ms=elapsed,loss=float(result[0].item()),memory=memory(mx)))
        if session.last_edit and session.last_edit["step"] == session.steps:
            events.append(session.last_edit)
    diagnostic = []
    for index in (order[0], order[-1]):
        camera, target = cameras[index], targets[index]
        tile = profile(mx,np,session.params,camera)
        with patch.object(differentiable,"loss_for",adaptive_session.loss_for):
            stages = probe(mx,session.params,target,camera,"bounded")
        cache.prepare(target)
        with patch.object(differentiable,"loss_for",cache):
            cached = probe(mx,session.params,target,camera,"bounded")
        diagnostic.append(dict(view=index,tile=tile,forward_reverse=stages,
                               cached_loss_vjp_ms=cached["loss_and_image_vjp_ms"]))
    return dict(initial_sha=identity, first_ms=steps[0]["ms"],warm_ms=median(row["ms"] for row in steps[2:]),
                steps=steps,diagnostic=diagnostic,events=events,cache=cache.metrics(),
                state_sha=digest_arrays(np,list(session.params.values())),thermal=live_guard())


def worker(args):
    require_inherited_lease()
    sys.path.insert(0,str(ROOT))
    import mlx.core as mx
    import numpy as np
    job = json.loads(args.worker)
    if job not in jobs("264"):
        raise ValueError("Unexpected profiling job")
    mx.set_cache_limit(6 * 2**30)
    result = run_profile(mx,np,job)
    write_report(args.out,dict(status="PASS",job=job,invariants=invariants(),runtime=metadata(),
        dependency_inventory_sha=hash_inventory(inventory()),result=result,
        output_checksums={"state_sha":result["state_sha"]}))
    return 0


def summarize(rows, phase):
    return [dict(job=row["job"],result=row["result"]) for row in indexed(rows,jobs(phase)).values()]


if __name__ == "__main__":
    args = parser().parse_args()
    sys.exit(worker(args) if args.worker else campaign(args,"264",Path(__file__).name,jobs,summarize,
        (*SOURCES,"run_phase261_integrated.py","run_phase201_foundation.py")))
