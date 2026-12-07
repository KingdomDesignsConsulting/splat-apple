"""Measure target-side reuse on the same frozen real-scene starts."""
from pathlib import Path
from statistics import median
import sys
from unittest.mock import patch

from phase147_evidence import indexed
from run_phase164_dense import parser
from run_phase231_foundation import campaign,real,scene_job
import run_phase226_integrated as integrated
import run_phase236_target_loss as synthetic


def jobs(_):
    return [scene_job("237",s,m,i,4096,256,192,20,600)
            for i,s in enumerate(("fern","bonsai"))
            for m in (("frozen","cache") if i==0 else ("cache","frozen"))]


def worker(args):
    with patch.object(synthetic,"jobs",jobs),patch.object(integrated,"real",real):
        return synthetic.worker(args)


def summarize(rows,stage):
    trials=[]
    identities={}
    for worker in indexed(rows,jobs(stage)).values():
        j,r=worker["job"],worker["result"]
        ident=(r["identity"],r["initial_rgb_sha"])
        if identities.setdefault(j["workload"],ident)!=ident:
            raise ValueError("Target-cache scene pair changed input tensors")
        steps=r["steps"]
        trials.append(dict(job=j,initial=r["initial"],final=r["final"],curve=r["curve"],
            first_ms=steps[0]["ms"],warm_ms=median(x["ms"] for x in steps[2:]),
            elapsed_ms=r["elapsed_ms"],peak_bytes=max(x["memory"]["peak"] for x in steps),
            retained_target_bytes=r["retained_target_bytes"]))
    return trials


if __name__=="__main__":
    args=parser().parse_args()
    sources=("run_phase231_foundation.py","run_phase236_target_loss.py","../../../../mlx_gs/training/cached_target_loss.py")
    sys.exit(worker(args) if args.worker else campaign(args,"237",Path(__file__).name,jobs,summarize,sources))
