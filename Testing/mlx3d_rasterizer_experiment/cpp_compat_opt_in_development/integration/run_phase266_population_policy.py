"""Counterbalance bounded edit cadence at equal scheduled addition budget."""
import json
from pathlib import Path
from statistics import median
import sys

from phase138_checkpoint import hash_inventory
from phase140_gpu_lease import require_inherited_lease
from phase147_evidence import indexed
from qualification_common import ROOT, invariants, inventory, metadata, write_report
from run_phase164_dense import parser
from run_phase231_foundation import campaign, frame_identity, scene_job
from run_phase261_integrated import SOURCES, run_trial

POLICIES = {"phase260": (120,128), "small-frequent": (60,64), "larger-spaced": (150,160)}


def jobs(stage):
    result = []
    names = tuple(POLICIES)
    for block in range(2):
        order = names if block == 0 else names[1:]+names[:1]
        for position, mode in enumerate(order):
            interval,growth = POLICIES[mode]
            job = scene_job(stage,"bonsai",mode,block,4096,256,192,20,600)
            result.append(dict(job,position=position,seed=job["seed"]+block,interval=interval,growth=growth,
                               max_points=6144,eval_every=30,checkpoint_every=0))
    return result


def worker(args):
    require_inherited_lease()
    sys.path.insert(0,str(ROOT))
    import mlx.core as mx
    import numpy as np

    job = json.loads(args.worker)
    if job not in jobs("266") or frame_identity(job["workload"],job["views"])[0] != job["asset_sha"]:
        raise ValueError("Unexpected edit-cadence job")
    mx.set_cache_limit(6*2**30)
    # Keep the frozen objective while isolating cadence from the cache interaction.
    result = run_trial(mx,np,dict(job,mode="dynamic-frozen"))
    write_report(args.out,dict(status="PASS",job=job,invariants=invariants(),runtime=metadata(),
        dependency_inventory_sha=hash_inventory(inventory()),result=result,
        output_checksums={k:result[k] for k in ("state_sha","initial_rgb_sha")}))
    return 0


def summarize(rows,stage):
    matched = {}
    matrix = []
    for row in indexed(rows,jobs(stage)).values():
        j,r = row["job"],row["result"]
        identity = (r["identity"],r["initial_rgb_sha"])
        if matched.setdefault(j["block"], identity) != identity:
            raise ValueError("Initial state differs across edit-cadence cells")
        outcomes = {str(v):next((sample["observed_ms"] for sample in r["curve"]
                                if sample["quality"]["held"]["psnr"]>=v),None) for v in (12.5,12.938)}
        matrix.append(dict(job=j, initial=r["initial"], final=r["final"], events=r["events"],curve=r["curve"],
            elapsed_ms=r["elapsed_ms"],warm_ms=median(x["ms"] for x in r["steps"][2:]),
            final_population=r["steps"][-1]["population"],observed_threshold_ms=outcomes,
            peak=max(x["memory"]["peak"] for x in r["steps"])))
    return matrix


if __name__ == "__main__":
    args = parser().parse_args()
    sys.exit(worker(args) if args.worker else campaign(args,"266",Path(__file__).name,jobs,summarize,
        (*SOURCES,"run_phase261_integrated.py")))
