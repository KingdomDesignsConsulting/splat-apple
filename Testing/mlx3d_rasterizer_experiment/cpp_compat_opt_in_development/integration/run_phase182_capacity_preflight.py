"""Compare preflight and frozen retry paths with the allocator cache retained."""
from contextlib import ExitStack
import gc
import json
from pathlib import Path
from statistics import median
import sys
import time
from unittest.mock import patch

from phase138_checkpoint import hash_inventory
from phase140_gpu_lease import require_inherited_lease
from phase147_evidence import indexed, parity
from qualification_common import HERE, ROOT, command, invariants, inventory, metadata, write_report
from run_phase164_dense import launch, memory, parser, release_api, render_frame, scene, trace
from run_phase166_168_workloads import sorter_module
from run_phase181_matched_capacity import CEILING, LABELS, jobs as prior_jobs, stable_gate, verify
import run_phase140_143 as harness

MODES = ("release", "phase155", "preflight")
ORDERS = (MODES, ("phase155", "preflight", "release"),
          ("preflight", "release", "phase155"), MODES[::-1])


def jobs(_):
    controls = [j for j in prior_jobs("181") if j["mode"]=="phase155" and j["density"]=="retry_keep"]
    return [dict(control,kind="preflight",density="dense",mode=mode)
            for block in range(4) for control in controls if control["block"]==block
            for mode in ORDERS[block]]


def summarize(rows,phase):
    results=list(indexed(rows,jobs(phase)).values())
    matrix=[]
    for block in range(4):
        modes={row["job"]["mode"]:row for row in results if row["job"]["block"]==block}
        control=modes["phase155"]
        comparisons={}
        for mode,row in modes.items():
            parity(control["output_checksums"],row["output_checksums"],LABELS)
            target=row["job"]["target"]
            active=row["job"]["active"]
            attempts=[target] if mode=="preflight" else [row["job"]["prior"],target]
            for i,frame in enumerate(row["frames"]):
                slots=attempts if i==0 else [target]
                if ([r["slots"] for r in frame["routes"]]!=slots
                        or any(r["route"]!="radix4" for r in frame["routes"])
                        or frame["counts"]["active"]!=active or frame["counts"]["sorted"]!=target):
                    raise ValueError(f"Unexpected dispatch, active count or slots: {mode} {block} {i}")
                observed=frame["preflight"]
                if mode=="preflight" and i==0:
                    if not observed or (observed["active"],observed["before"],observed["after"])!=(active,row["job"]["prior"],target):
                        raise ValueError("Preflight did not predict matching dense capacity")
                elif observed is not None:
                    raise ValueError("Unexpected preflight on a control or warmed frame")
            if row["transition_memory"]["cache"] <= 0:
                raise ValueError("The cache-retained fixture unexpectedly had no cached allocation")
            times=[f["wall_ms"] for f in row["frames"]]
            comps={}
            for ref in ("phase155","release"):
                ref_times=[f["wall_ms"] for f in modes[ref]["frames"]]
                comps[ref]=dict(first=times[0]-ref_times[0],
                                warm=median(x-y for x,y in zip(times[1:],ref_times[1:])))
            comparisons[mode]=dict(first=times[0],warm=median(times[1:]),
                transition_cache=row["transition_memory"]["cache"],
                transition_live=row["transition_memory"]["active"],
                peak=max(f["memory"]["peak"] for f in row["frames"]),
                final_cache=row["frames"][-1]["memory"]["cache"],
                preflight_ms=(row["frames"][0]["preflight"] or {}).get("ms"),
                first_attempts=len(attempts),paired=comps)
        matrix.append(dict(block=block,seed=control["job"]["seed"],target=control["job"]["target"],modes=comparisons))
    return matrix


def worker(args):
    require_inherited_lease()
    sys.path.insert(0,str(ROOT))
    import mlx.core as mx
    import numpy as np
    from mlx_gs.core.gaussians import Gaussians
    from mlx_gs.renderer.experimental_m4 import ExperimentalM4Renderer
    from phase182_capacity_preflight import PreflightM4Renderer
    from bench_phase49_breakdown import camera

    job=json.loads(args.worker)
    mx.set_cache_limit(6*2**30)
    base=scene(mx,np,Gaussians,job["seed"],700000)
    dense=Gaussians(means=base.means*mx.array([.78,.78,1.]),scales=base.scales+np.log(1.14),
        quaternions=base.quaternions,opacities=base.opacities,sh_coeffs=base.sh_coeffs)
    mx.eval(dense.means,dense.scales)
    if job["mode"]=="release":
        engine=release_api().PersistentCppCompatRenderer(base)
    else:
        factory=PreflightM4Renderer if job["mode"]=="preflight" else ExperimentalM4Renderer
        engine=factory(base,supported_device=True)
    history=[render_frame(mx,np,engine,camera(2560,1440,3+i//2),f"moderate_{i}",hash_rgb=False)
             for i in range(5)]
    start=time.perf_counter()
    engine.update(dense)
    update_ms=(time.perf_counter()-start)*1000
    if engine._renderer._capacity!=job["prior"]:
        raise ValueError("Inherited reserve differs from the verified Phase 181 path")
    del base
    gc.collect()
    transition_memory=memory(mx)
    frames=[]
    for tag in LABELS:
        routes=[]
        with ExitStack() as stack:
            trace(sorter_module(engine),stack,routes)
            row=render_frame(mx,np,engine,camera(2560,1440,3),tag)
        frames.append(dict(row,routes=routes,preflight=getattr(engine,"last_preflight",None)))
    write_report(args.out,dict(status="PASS",job=job,invariants=invariants(),runtime=metadata(),
        dependency_inventory_sha=hash_inventory(inventory()),frames=frames,history=history,update_ms=update_ms,
        output_checksums={f["tag"]:f["rgb"] for f in frames},transition_memory=transition_memory,
        thermal=command(["pmset","-g","therm"])[1].strip(),gpu_ceiling=CEILING))
    return 0


if __name__=="__main__":
    args=parser().parse_args()
    if args.worker:
        sys.exit(worker(args))
    with patch.object(harness,"stable_gpu_gate",stable_gate),patch.object(harness,"verify",verify):
        sys.exit(launch(args,"182",Path(__file__).name,jobs,summarize,
            ("run_phase164_dense.py","run_phase166_168_workloads.py","phase166_scene_inputs.py",
             "phase182_capacity_preflight.py","run_phase181_matched_capacity.py",
             "qualification_evidence/phase171_180/phase171_history_1.json")))
