"""Qualify a bounded 25,000-point dynamic training and recovery configuration."""
import json
from pathlib import Path
from statistics import median
import sys
from time import perf_counter

from phase138_checkpoint import hash_inventory
from phase140_gpu_lease import require_inherited_lease
from phase147_evidence import indexed
from qualification_common import ROOT, invariants, inventory, metadata, write_report
from run_phase164_dense import memory, parser
from run_phase192_training import digest_arrays
from run_phase200_training import live_guard
from run_phase201_foundation import synthetic
from run_phase231_foundation import campaign, profile
from run_phase256_practical import recover, state
from run_phase261_integrated import SOURCES


def jobs(stage):
    return [dict(stage=stage,kind="synthetic",workload="25000x256",density="bounded",mode="dynamic-frozen",
                 block=i,n=25000,w=256,h=256,seed=26901+i,footprint=.025,gpu_ceiling=35,steps=160)
            for i in range(2)]


def run_scale(mx,np,job,directory):
    from mlx_gs.training.bounded_tiles import render
    from mlx_gs.training.practical_session import PopulationPolicy, PracticalSession

    params,cameras,teacher,_=synthetic(mx,np,job)
    targets=[render(teacher,camera) for camera in cameras]
    mx.eval(targets)
    identity=digest_arrays(np,[*params.values(),*targets,*[camera.W2C for camera in cameras]])
    policy=PopulationPolicy(interval=40,growth=32,min_points=1024,max_points=job["n"] + job.get("growth_budget", 256))
    session=PracticalSession(params,identity,policy,[0,1,2],job["seed"])
    metrics,events,recoveries=[],[],[]
    directory.mkdir(exist_ok=False)
    start=perf_counter()
    live_guard()
    while session.steps<job["steps"]:
        index=session.next_view()
        tick=perf_counter()
        if session.steps in job.get("recover_at", (64, 128)):
            path=directory/f"iteration-{session.steps}.splat"
            session,result,receipt=recover(mx,np,session,cameras[index],targets[index],path)
            recoveries.append(receipt)
            diagnostic=True
        else:
            result=session.step(targets[index],cameras[index])
            diagnostic=False
        metrics.append(dict(step=session.steps,ms=(perf_counter()-tick)*1000,
                            loss=float(result[0].item()),population=len(session.ids),memory=memory(mx),
                            includes_recovery=diagnostic))
        if session.last_edit and session.last_edit["step"]==session.steps:
            events.append(session.last_edit)
        if session.steps%32==0:
            live_guard()
    elapsed=(perf_counter()-start)*1000
    sample=profile(mx,np,session.params,cameras[3])
    return dict(initial_sha=identity,state_sha=digest_arrays(np,state(session)),elapsed_ms=elapsed,steps=metrics,
                ordinary_warm_ms=median(row["ms"] for row in metrics[2:] if not row["includes_recovery"]),
                events=events,recoveries=recoveries,final_population=len(session.ids),
                final_interactions=sample["interactions"],final_occupancy_quantiles=sample["occupancy"],
                peak_bytes=max(row["memory"]["peak"] for row in metrics),thermal=live_guard())


def worker(args):
    require_inherited_lease()
    sys.path.insert(0,str(ROOT))
    import mlx.core as mx
    import numpy as np
    job=json.loads(args.worker)
    if job not in jobs("269"):
        raise ValueError("Unexpected scale job")
    mx.set_cache_limit(6*2**30)
    result=run_scale(mx,np,job,args.out.with_suffix(".private"))
    write_report(args.out,dict(status="PASS",job=job,invariants=invariants(),runtime=metadata(),
        dependency_inventory_sha=hash_inventory(inventory()),result=result,
        output_checksums={"state_sha":result["state_sha"]}))
    return 0


def summarize(rows,stage):
    return [dict(job=row["job"],result=row["result"]) for row in indexed(rows,jobs(stage)).values()]


if __name__=="__main__":
    args=parser().parse_args()
    sys.exit(worker(args) if args.worker else campaign(args,"269",Path(__file__).name,jobs,summarize,
        (*SOURCES,"run_phase201_foundation.py")))
