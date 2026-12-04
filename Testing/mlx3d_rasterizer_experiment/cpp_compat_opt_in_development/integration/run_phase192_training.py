"""Deterministic training baseline with separate synchronized stage diagnostics."""
import hashlib
import json
from pathlib import Path
from statistics import median
import sys
from time import perf_counter
from unittest.mock import patch

from phase138_checkpoint import hash_inventory
from phase140_gpu_lease import require_inherited_lease
from phase147_evidence import indexed
from qualification_common import ROOT, invariants, inventory, memory_pressure_gate, metadata, write_report
from run_phase164_dense import launch, memory, parser
from run_phase181_matched_capacity import stable_gate, verify
import run_phase140_143 as harness
import phase140_gpu_lease as gpu_lease
import re


FIELDS = ("means","scales","quaternions","opacities","sh_coeffs")
RATES = (.00016,.005,.001,.05,.0025)
SOURCES = ("run_phase164_dense.py","run_phase181_matched_capacity.py", *(
    "../../../../"+path for path in (
        "mlx_gs/core/gaussians.py","mlx_gs/renderer/projection.py","mlx_gs/renderer/renderer.py",
        "mlx_gs/renderer/rasterizer.py","mlx_gs/renderer/rasterizer_metal.py",
        "mlx_gs/training/trainer.py","mlx_gs/training/losses.py",
    )
))


def jobs(_):
    return [dict(kind="training",workload="synthetic",density="16x32",mode="python",
                 block=i,seed=19201+i,steps=12,gpu_ceiling=35) for i in range(2)]


def digest_arrays(np, arrays):
    sha=hashlib.sha256()
    for array in arrays:
        value=np.ascontiguousarray(np.asarray(array))
        sha.update(repr((value.shape,value.dtype.str)).encode())
        sha.update(value.tobytes())
    return sha.hexdigest()


def fixture(mx,np,seed):
    from mlx_gs.training.trainer import Camera

    rng=np.random.default_rng(seed)
    n=16
    values=(rng.uniform([-.9,-.7,2.5],[.9,.7,4],(n,3)),
            rng.uniform(-2.9,-1.8,(n,3)), rng.normal([1,0,0,0],.12,(n,4)),
            rng.uniform(-1.2,.7,(n,1)),rng.uniform(-.8,.8,(n,1,3)))
    params={k:mx.array(v.astype(np.float32)) for k,v in zip(FIELDS,values)}
    cameras=[]
    for x in (-.16,0,.15,.27):
        pose=np.eye(4,dtype=np.float32)
        pose[0,3]=x
        cameras.append(Camera(32,32,28,29,16,16,mx.array(pose)))
    teacher=dict(params, opacities=params["opacities"]+.32, sh_coeffs=params["sh_coeffs"]+.22)
    return params,teacher,cameras


def worker(args):
    require_inherited_lease()
    sys.path.insert(0,str(ROOT))
    import mlx.core as mx
    import mlx.optimizers as optim
    import numpy as np
    from mlx_gs.renderer.renderer import render
    from mlx_gs.training.losses import d_ssim_loss,l1_loss
    from mlx_gs.training.trainer import train_step

    job=json.loads(args.worker)
    if job not in jobs("192"):
        raise ValueError("Unexpected baseline identity")
    mx.set_cache_limit(6*2**30)
    start=perf_counter()
    params,teacher,cameras=fixture(mx,np,job["seed"])
    mx.eval(params,teacher,[c.W2C for c in cameras])
    init_ms=(perf_counter()-start)*1000
    start=perf_counter()
    targets=[render(teacher,c) for c in cameras]
    mx.eval(targets)
    target_ms=(perf_counter()-start)*1000
    identity=dict(initial=digest_arrays(np,params.values()),targets=digest_arrays(np,targets),
                  cameras=digest_arrays(np,[c.W2C for c in cameras]))
    optimizer={key:optim.Adam(rate) for key,rate in zip(FIELDS,RATES)}
    steps=[]
    for i in range(job["steps"]):
        j=i%3
        start=perf_counter()
        loss,image,psnr,norms=train_step(params,optimizer,targets[j],cameras[j])
        mx.eval(params,loss,image,psnr,norms,[o.state for o in optimizer.values()])
        elapsed=(perf_counter()-start)*1000
        row=dict(loss=float(loss.item()),psnr=float(psnr.item()),milliseconds=elapsed,
                 norms={k:float(v.item()) for k,v in norms.items()},memory=memory(mx))
        if not np.isfinite([row["loss"],row["psnr"],*row["norms"].values()]).all():
            raise FloatingPointError("Training loss, PSNR or gradient norm is nonfinite")
        steps.append(row)

    def evaluate(params):
        images=[render(params,c) for c in cameras]
        mx.eval(images)
        return [float(-10*np.log10(max(np.mean((np.asarray(a)-np.asarray(b))**2),1e-10)))
                for a,b in zip(images,targets)]
    reference,_,_=fixture(mx,np,job["seed"])
    before,after=evaluate(reference),evaluate(params)
    # Separate stage probe after measuring ordinary complete steps.
    probes=[]
    for _ in range(3):
        tick=perf_counter()
        image=render(params,cameras[0])
        mx.eval(image)
        f=perf_counter()
        loss,pixel_grad=mx.value_and_grad(lambda img:.8*l1_loss(img,targets[0])+.2*d_ssim_loss(img,targets[0]))(image)
        mx.eval(loss,pixel_grad)
        l=perf_counter()
        _,grads=mx.vjp(lambda *values:render(dict(zip(FIELDS,values)),cameras[0]),
                       [params[k] for k in FIELDS],[pixel_grad])
        mx.eval(grads)
        b=perf_counter()
        optimizer_probes=[optim.Adam(rate) for rate in RATES]
        updated=[o.apply_gradients({k:g},{k:params[k]}) for k,g,o in zip(FIELDS,grads,optimizer_probes)]
        mx.eval(updated,[o.state for o in optimizer_probes])
        end=perf_counter()
        probes.append(dict(forward_ms=(f-tick)*1000,loss_and_image_gradient_ms=(l-f)*1000,
                           regenerated_forward_and_vjp_ms=(b-l)*1000,optimizer_ms=(end-b)*1000))
    write_report(args.out,dict(status="PASS",job=job,invariants=invariants(),runtime=metadata(),
        dependency_inventory_sha=hash_inventory(inventory()),identity=identity,init_ms=init_ms,
        target_ms=target_ms,steps=steps,stage_probes=probes,psnr_before=before,psnr_after=after,
        output_checksums={"parameters":digest_arrays(np,params.values())},
        free_at_end=memory_pressure_gate()))
    return 0


def summarize(rows,phase):
    out=[]
    for row in indexed(rows,jobs(phase)).values():
        steps=row["steps"]
        if len(steps)!=row["job"]["steps"] or any(set(s["norms"])!=set(FIELDS) for s in steps):
            raise ValueError("Incomplete baseline")
        warm=median(s["milliseconds"] for s in steps[1:])
        out.append(dict(seed=row["job"]["seed"], first_ms=steps[0]["milliseconds"],
                        warm_ms=warm, iterations_per_second=1000/warm,
                        heldout_psnr=[row["psnr_before"][-1],row["psnr_after"][-1]],
                        peak=max(s["memory"]["peak"] for s in steps)))
    return out


def run(args):
    # Archived lease sources are immutable. Extend the process filter in this
    # parent so training launched through either ordinary CLI has precedence.
    pattern=re.compile(r"(?:train_mlx\.py|train_torch\.py|benchmark_mlx_vs_torch\.py|" +
                       gpu_lease.LEGACY.pattern + ")$")
    with patch.object(gpu_lease,"LEGACY",pattern),patch.object(harness,"stable_gpu_gate",stable_gate),patch.object(harness,"verify",verify):
        return launch(args,"192",Path(__file__).name,jobs,summarize,SOURCES)


if __name__=="__main__":
    args=parser().parse_args()
    sys.exit(worker(args) if args.worker else run(args))
