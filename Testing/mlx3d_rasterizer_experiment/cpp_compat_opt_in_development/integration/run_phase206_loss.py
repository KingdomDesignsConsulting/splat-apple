"""A/B the separable loss at matched scale and verify its VJP before training."""
import json
from pathlib import Path
from statistics import median
import sys
from time import perf_counter
from unittest.mock import patch

from phase138_checkpoint import hash_inventory
from phase140_gpu_lease import require_inherited_lease
from phase147_evidence import indexed
from phase191_training_lease import run_campaign
from qualification_common import ROOT,invariants,inventory,metadata,write_report
from run_phase164_dense import parser
from run_phase192_training import digest_arrays
from run_phase201_foundation import qualify


def jobs(_):
    control=dict(kind="loss_contract",workload="ssim",density="exact",mode="validate",block=0,seed=20601,gpu_ceiling=35)
    return [control,*[
        dict(kind="scale",workload=f"4096x{size}",density="common",mode=mode,block=block,seed=20602+block,
             n=4096,w=size,h=size,footprint=.04,steps=16,cameras=4,sh_degree=0,population="fixed",gpu_ceiling=35)
        for block,size in enumerate((128,256))
        for mode in (("original","separable") if block==0 else ("separable","original"))
    ]]


def check(mx,np):
    from mlx_gs.training.differentiable import loss_for as original
    from mlx_gs.training.separable_loss import loss_for as candidate
    rng=np.random.default_rng(20601)
    results=[]
    for h,w in ((1,3),(11,13),(48,36),(128,128),(256,256)):
        image=mx.array(rng.uniform(.01,.99,(h,w,3)).astype(np.float32))
        target=mx.array(rng.uniform(.01,.99,(h,w,3)).astype(np.float32))
        measurements=[[],[]]
        results_pair={}
        funcs=(original,candidate)
        for i in range(6):
            for k in ((0,1) if i%2==0 else (1,0)):
                tick=perf_counter()
                loss,g=mx.value_and_grad(funcs[k])(image,target)
                mx.eval(loss,g)
                measurements[k].append((perf_counter()-tick)*1000)
                results_pair[k]=(np.asarray(loss),np.asarray(g))
        a,b=results_pair[0],results_pair[1]
        np.testing.assert_allclose(a[0],b[0],atol=5e-7,rtol=2e-6)
        np.testing.assert_allclose(a[1],b[1],atol=2e-7,rtol=2e-4)
        results.append(dict(shape=[h,w],loss_abs=float(np.abs(a[0]-b[0])),
                            grad_abs=float(np.max(np.abs(a[1]-b[1]))),
                            timings=measurements))
    return results


def worker(args):
    require_inherited_lease()
    sys.path.insert(0,str(ROOT))
    import mlx.core as mx
    import mlx.optimizers as optim
    import numpy as np
    from mlx_gs.training import differentiable,separable_loss

    job=json.loads(args.worker)
    mx.set_cache_limit(6*2**30)
    if job["kind"]=="loss_contract":
        result=dict(contract=check(mx,np))
        checksum=digest_arrays(np,[[r["grad_abs"] for r in result["contract"]]])
    else:
        fn=separable_loss.loss_for if job["mode"]=="separable" else differentiable.loss_for
        with patch.object(differentiable,"loss_for",fn):
            result=qualify(mx,np,optim,dict(job,mode="native"))
        checksum=result["parameter_sha"]
    write_report(args.out,dict(status="PASS",job=job,result=result,invariants=invariants(),runtime=metadata(),
        dependency_inventory_sha=hash_inventory(inventory()),output_checksums={"result":checksum}))
    return 0


def summarize(rows,phase):
    out=[]
    items=indexed(rows,jobs(phase))
    pairs={}
    for row in items.values():
        j,r=row["job"],row["result"]
        if "contract" in r:
            out.append(dict(job=j,contract=r["contract"]))
        else:
            if pairs.setdefault(j["block"],r["identity"])!=r["identity"]:
                raise ValueError("Unmatched initialization")
            out.append(dict(job=j,warm_ms=median(x["ms"] for x in r["steps"][2:]),
                            peak_bytes=max(x["memory"]["peak"] for x in r["steps"]),final=r["final"]))
    return out


if __name__=="__main__":
    args=parser().parse_args()
    sources=("run_phase201_foundation.py","phase191_training_lease.py","run_phase200_training.py",
             "run_phase192_training.py","phase199_real_training_inputs.py",
             *("../../../../mlx_gs/"+s for s in ("training/separable_loss.py","training/losses.py",
                "training/differentiable.py","renderer/projected_metal.py","renderer/projection.py",
                "renderer/renderer.py","renderer/rasterizer.py","core/gaussians.py")))
    sys.exit(worker(args) if args.worker else run_campaign(args,"206",Path(__file__).name,jobs,summarize,sources))
