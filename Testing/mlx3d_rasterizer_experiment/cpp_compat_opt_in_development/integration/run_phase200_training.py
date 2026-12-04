"""Guarded, matched fixed-population training and optimizer qualification."""
import json
from pathlib import Path
from statistics import median
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

from phase138_checkpoint import hash_inventory
from phase140_gpu_lease import require_inherited_lease
from phase147_evidence import indexed
from phase191_training_lease import run_campaign
from phase199_real_training_inputs import asset_identity
from qualification_common import ROOT, command, digest, invariants, inventory, memory_pressure_gate, metadata, write_report
from run_phase164_dense import memory, parser
from run_phase192_training import FIELDS, RATES, digest_arrays, fixture


def jobs(_):
    work=[dict(kind="optimizer",workload="adam",density="small_medium",mode="compare",
               block=0,seed=19801,gpu_ceiling=35)]
    for block in range(2):
        for mode in (("reference","native") if block==0 else ("native","reference")):
            work.append(dict(kind="train",workload="synthetic",density="16x32",mode=mode,
                             block=block,seed=19201+block,steps=24,gpu_ceiling=35))
    for block,name in enumerate(("fern","bonsai")):
        sha,_,_=asset_identity(name)
        for mode in (("reference","native") if block==0 else ("native","reference")):
            work.append(dict(kind="train",workload=name,density="64x48x36",mode=mode,
                             block=block,seed=20001+block,steps=16,gpu_ceiling=35,asset_sha=sha))
    return work


def optimizer_probe(mx,np,optim):
    @mx.compile
    def grouped(positions,m,v,g,rates):
        next_m=[.9*x+.1*d for x,d in zip(m,g)]
        next_v=[.999*x+.001*mx.square(d) for x,d in zip(v,g)]
        return ([p-l*mm/(mx.sqrt(vv)+1e-8) for p,l,mm,vv in zip(positions,rates,next_m,next_v)],
                next_m,next_v)
    results=[]
    rng=np.random.default_rng(19801)
    for n in (16,4096):
        start=[mx.array(rng.normal(0,.1,(n,d)).astype(np.float32)) for d in (3,3,4,1,3)]
        gradients=[[mx.array(rng.normal(0,.02,p.shape).astype(np.float32)) for p in start] for _ in range(20)]
        rates=[mx.array(rate,dtype=mx.float32) for rate in RATES]
        optimizers=[optim.Adam(rate) for rate in RATES]
        reference=start
        candidate=start,[mx.zeros_like(p) for p in start],[mx.zeros_like(p) for p in start]
        mx.eval(start,gradients,candidate)
        clocks=[[],[]]
        for i,g in enumerate(gradients):
            def ordinary():
                nonlocal reference
                reference=[o.apply_gradients({"v":d},{"v":p})["v"] for o,d,p in zip(optimizers,g,reference)]
                mx.eval(reference,[o.state for o in optimizers])
            def compiled():
                nonlocal candidate
                candidate=grouped(*candidate,g,rates)
                mx.eval(candidate)
            operations = ((0,ordinary),(1,compiled))
            for key,op in operations if i%2==0 else operations[::-1]:
                t=perf_counter()
                op()
                clocks[key].append((perf_counter()-t)*1000)
        refs=[reference,[o.state["v"]["m"] for o in optimizers],[o.state["v"]["v"] for o in optimizers]]
        errors=[]
        for r,c in zip(refs,candidate):
            for expected,actual in zip(r,c):
                np.testing.assert_allclose(np.asarray(actual),np.asarray(expected),atol=3e-7,rtol=2e-5)
                errors.append(float(np.max(np.abs(np.asarray(actual)-np.asarray(expected)))))
        results.append(dict(population=n,clocks_ms=clocks,max_abs=max(errors),memory=memory(mx)))
    return results


def state_arrays(session):
    return [*session.params.values(),*(o.state[k][m] for k,o in session.optimizers.items()
                                      for m in ("m","v")),
            *(o.state["step"] for o in session.optimizers.values())]


def checkpoint_test(mx,np,session,identity,target,camera):
    from mlx_gs.training.training_session import Session
    with TemporaryDirectory(prefix="splat-training-checkpoint-") as folder:
        path=Path(folder)/"state.npz"
        tick=perf_counter()
        session.save(path)
        save_ms=(perf_counter()-tick)*1000
        tick=perf_counter()
        loaded=Session.load(path,identity)
        mx.eval(state_arrays(loaded))
        load_ms=(perf_counter()-tick)*1000
        if loaded.steps!=session.steps:
            raise ValueError("Step counter changed during round trip")
        for a,b in zip(state_arrays(session),state_arrays(loaded)):
            np.testing.assert_array_equal(np.asarray(a),np.asarray(b))
        try:
            Session.load(path,identity+"-wrong")
        except ValueError:
            pass
        else:
            raise ValueError("Mismatched checkpoint identity was accepted")
        next_loss,_,_=loaded.step(target,camera)
        return dict(sha256=digest(path),bytes=path.stat().st_size,save_ms=save_ms,load_ms=load_ms,
                    next_parameters={k:np.asarray(v) for k,v in loaded.params.items()},
                    next_loss=float(next_loss.item()),step=loaded.steps)


def live_guard():
    if memory_pressure_gate()<20:
        raise MemoryError("Training memory admission floor")
    _,thermal,_=command(["pmset","-g","therm"],timeout=10)
    lowered=thermal.lower()
    if "critical" in lowered or "severe" in lowered:
        raise RuntimeError("Thermal safeguard interrupted training")
    return thermal.strip()


def train(mx,np,optim,job):
    from mlx_gs.training.differentiable import loss_for, render as native
    from mlx_gs.training.mlx_training_reference import render as reference
    from mlx_gs.training.training_session import Session
    from mlx_gs.training.losses import ssim
    from phase199_real_training_inputs import fixture as real_fixture

    tick=perf_counter()
    asset=None
    if job["workload"]=="synthetic":
        params,teacher,cameras=fixture(mx,np,job["seed"])
        targets=[reference(teacher,c) for c in cameras]
    else:
        sha,files,registered=asset_identity(job["workload"])
        if sha!=job["asset_sha"]:
            raise ValueError("Source training images changed")
        asset=dict(sha=sha,file_checksums=files,registered=registered)
        params,cameras,targets=real_fixture(mx,np,job["workload"],job["seed"])
    mx.eval(params,targets,[c.W2C for c in cameras])
    setup_ms=(perf_counter()-tick)*1000
    schedule=tuple(i%(len(cameras)-1) for i in range(job["steps"]))
    identity=digest_arrays(np,[*params.values(),*targets,*[c.W2C for c in cameras]])
    heldout=len(cameras)-1
    use_native=job["mode"]=="native"
    raster=native if use_native else reference
    session=Session(params,identity) if use_native else None
    optimizers={k:optim.Adam(rate) for k,rate in zip(FIELDS,RATES)}

    def quality(state):
        images=[raster(state,c) for c in cameras]
        metrics=[(mx.mean(mx.square(im-target)),ssim(im[None],target[None]),loss_for(im,target))
                 for im,target in zip(images,targets)]
        mx.eval(metrics)
        return [dict(psnr=float(-10*np.log10(max(float(mse.item()),1e-10))),
                     ssim=float(sim.item()),loss=float(loss.item())) for mse,sim,loss in metrics]
    # Startup validation separately measures first rendering, including compilation.
    tick=perf_counter()
    initial=quality(params)
    initial_ms=(perf_counter()-tick)*1000
    steps=[]
    thermal=[]
    checkpoint=None
    for i,j in enumerate(schedule):
        target,camera=targets[j],cameras[j]
        if use_native and i==8:
            checkpoint=checkpoint_test(mx,np,session,identity,target,camera)
        tick=perf_counter()
        if use_native:
            loss,image,g=session.step(target,camera)
            params=session.params
        else:
            def objective(p):
                image=raster(p,camera)
                return loss_for(image,target),image
            (loss,image),g=mx.value_and_grad(objective)(params)
            params={k:optimizers[k].apply_gradients({k:g[k]},{k:params[k]})[k] for k in FIELDS}
            tensors=[loss,image,*g.values(),*params.values(),
                     *(o.state[k][m] for k,o in optimizers.items() for m in ("m","v"))]
            finite=mx.all(mx.stack([mx.all(mx.isfinite(x)) for x in tensors]))
            mx.eval(params,loss,image,g,[o.state for o in optimizers.values()],finite)
            if not finite.item():
                raise FloatingPointError("Nonfinite reference step")
        step_ms=(perf_counter()-tick)*1000
        if checkpoint is not None and i==8:
            max_abs=0.
            for name,expected in checkpoint.pop("next_parameters").items():
                value=np.asarray(params[name])
                np.testing.assert_allclose(value,expected,atol=5e-6,rtol=2e-4)
                max_abs=max(max_abs,float(np.max(np.abs(value-expected))))
            checkpoint["next_parameter_max_abs"]=max_abs
            np.testing.assert_allclose(float(loss.item()),checkpoint["next_loss"],atol=2e-6,rtol=2e-4)
        norms={k:float(mx.linalg.norm(v).item()) for k,v in g.items()}
        steps.append(dict(ms=step_ms,view=j,loss=float(loss.item()),gradient_norms=norms,memory=memory(mx)))
        if (i+1)%8==0:
            thermal.append(live_guard())
    final=quality(params)
    if len(final)!=len(cameras) or heldout in schedule:
        raise ValueError("Held-out test crossed the deterministic train split")
    return dict(asset=asset,identity=identity,views=len(cameras),population=params["means"].shape[0],
                setup_ms=setup_ms,initial_quality_ms=initial_ms,steps=steps,initial=initial,final=final,
                thermal=thermal,checkpoint=checkpoint),{"parameters":digest_arrays(np,params.values())}


def worker(args):
    require_inherited_lease()
    sys.path.insert(0,str(ROOT))
    import mlx.core as mx
    import mlx.optimizers as optim
    import numpy as np
    job=json.loads(args.worker)
    if job not in jobs("200"):
        raise ValueError("Unexpected final training identity")
    mx.set_cache_limit(6*2**30)
    if job["kind"]=="optimizer":
        result=optimizer_probe(mx,np,optim)
        outputs={"errors":digest_arrays(np,[[g["max_abs"] for g in result]])}
    else:
        result,outputs=train(mx,np,optim,job)
    write_report(args.out,dict(status="PASS",job=job,invariants=invariants(),runtime=metadata(),
        dependency_inventory_sha=hash_inventory(inventory()),result=result,memory=memory(mx),
        output_checksums=outputs))
    return 0


def summarize(rows,phase):
    matrix=list(indexed(rows,jobs(phase)).values())
    out=[]
    control={}
    for row in matrix:
        job,result=row["job"],row["result"]
        if job["kind"]=="optimizer":
            out.append(dict(job=job,result=result))
            continue
        key=job["workload"],job["seed"]
        if control.setdefault(key,result["identity"])!=result["identity"]:
            raise ValueError("Reference and native dataset, camera or initialization differs")
        if len(result["steps"])!=job["steps"]:
            raise ValueError("Incomplete training history")
        warm=median(x["ms"] for x in result["steps"][1:])
        out.append(dict(job=job,first_ms=result["steps"][0]["ms"],warm_ms=warm,iterations_per_second=1000/warm,
                        total_ms=sum(x["ms"] for x in result["steps"]),initial=result["initial"],final=result["final"],
                        peak=max(x["memory"]["peak"] for x in result["steps"]),checkpoint=result["checkpoint"]))
    return out


if __name__=="__main__":
    args=parser().parse_args()
    sources=("phase191_training_lease.py","run_phase192_training.py","phase199_real_training_inputs.py",
             "phase166_scene_inputs.py","phase166_scene_manifest.json",*("../../../../mlx_gs/"+p for p in (
                 "training/training_session.py","training/mlx_training_reference.py","training/differentiable.py",
                 "training/losses.py","training/trainer.py","renderer/projected_metal.py","renderer/renderer.py",
                 "renderer/rasterizer.py","renderer/projection.py","core/gaussians.py")))
    sys.exit(worker(args) if args.worker else run_campaign(args,"200",Path(__file__).name,jobs,summarize,sources))
