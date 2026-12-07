"""Compare frozen and cached target DSSIM on repeatable complete steps."""
import json
from pathlib import Path
from statistics import median
import sys
from time import perf_counter
from unittest.mock import patch

from phase138_checkpoint import hash_inventory
from phase140_gpu_lease import require_inherited_lease
from phase147_evidence import indexed
from qualification_common import ROOT,invariants,inventory,metadata,write_report
from run_phase164_dense import memory,parser
from run_phase192_training import digest_arrays
from run_phase226_integrated import run
from run_phase231_foundation import campaign


def jobs(_):
    return [dict(kind="loss_contract",workload="target_cache",density="contract",mode="cache",block=0,
                 seed=23601,gpu_ceiling=35)] + [
        dict(kind="integrated",workload="4096x256x256",density="s.035",mode=mode,block=i+1,
             seed=20106,gpu_ceiling=35,n=4096,w=256,h=256,footprint=.035,steps=40)
        for i,modes in enumerate((("frozen","cache"),("cache","frozen"))) for mode in modes]


def contract(mx,np):
    from mlx_gs.training.cached_target_loss import TargetLossCache
    from mlx_gs.training.separable_loss import loss_for
    rng=np.random.default_rng(23601)
    data=[]
    for h,w in ((1,3),(36,48),(96,128),(192,256),(256,256),(512,512)):
        cache=TargetLossCache()
        im,t=(mx.array(rng.uniform(0,1,(h,w,3)).astype(np.float32)) for _ in range(2))
        start=perf_counter()
        cache.prepare(t)
        setup=(perf_counter()-start)*1000
        outputs=[]
        timings=[]
        for fn in (loss_for,cache):
            iteration=[]
            for _ in range(6):
                tick=perf_counter()
                value,grad=mx.value_and_grad(lambda image:fn(image,t))(im)
                mx.eval(value,grad)
                iteration.append((perf_counter()-tick)*1000)
            outputs.append((np.asarray(value),np.asarray(grad)))
            timings.append(iteration)
        (a,g),(b,k)=outputs
        np.testing.assert_allclose(a,b,atol=5e-7,rtol=2e-6)
        np.testing.assert_allclose(g,k,atol=2e-7,rtol=2e-4)
        data.append(dict(shape=[h,w],loss_abs=float(np.abs(a-b)),grad_abs=float(np.max(np.abs(g-k))),
                         prepare_ms=setup,timings=timings,retained_bytes=cache.bytes,
                         image_vjp_sha=digest_arrays(np,[k]),memory=memory(mx)))
    return data


def worker(args):
    require_inherited_lease()
    sys.path.insert(0,str(ROOT))
    import mlx.core as mx
    import numpy as np
    from mlx_gs.training import adaptive_session
    from mlx_gs.training.cached_target_loss import TargetLossCache
    job=json.loads(args.worker)
    if job not in jobs("236"):
        raise ValueError("Unexpected target moment experiment")
    mx.set_cache_limit(6*2**30)
    if job["kind"]=="loss_contract":
        result=dict(contract=contract(mx,np))
        hashes={str(row["shape"]):row["image_vjp_sha"] for row in result["contract"]}
    else:
        loss=TargetLossCache() if job["mode"]=="cache" else adaptive_session.loss_for
        with patch.object(adaptive_session,"loss_for",loss):
            result=run(mx,np,dict(job,mode="candidate"))
        result["retained_target_bytes"]=getattr(loss,"bytes",0)
        hashes={k:result[k] for k in ("initial_rgb_sha","state_sha")}
    write_report(args.out,dict(status="PASS",job=job,invariants=invariants(),runtime=metadata(),
        dependency_inventory_sha=hash_inventory(inventory()),result=result,output_checksums=hashes))
    return 0


def summarize(rows,phase):
    output=[]
    starts=set()
    for row in indexed(rows,jobs(phase)).values():
        j,r=row["job"],row["result"]
        if j["kind"]=="loss_contract":
            output.append(dict(job=j,contract=r["contract"]))
        else:
            starts.add((r["identity"],r["initial_rgb_sha"]))
            output.append(dict(job=j,retained_target_bytes=r["retained_target_bytes"],
                               warm_ms=median(s["ms"] for s in r["steps"][2:]),elapsed_ms=r["elapsed_ms"],
                               peak_bytes=max(s["memory"]["peak"] for s in r["steps"]),final=r["final"]))
    if len(starts)!=1:
        raise ValueError("Target-loss timing starts differ")
    return output


if __name__=="__main__":
    args=parser().parse_args()
    sources=("run_phase231_foundation.py","../../../../mlx_gs/training/cached_target_loss.py")
    sys.exit(worker(args) if args.worker else campaign(args,"236",Path(__file__).name,jobs,summarize,sources))
