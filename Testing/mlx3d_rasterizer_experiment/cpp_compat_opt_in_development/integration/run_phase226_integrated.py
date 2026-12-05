"""Run matched integrated training, real-scene quality, and live recovery."""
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
from qualification_common import ROOT, invariants, inventory, memory_pressure_gate, metadata, write_report
from run_phase164_dense import memory, parser
from run_phase192_training import digest_arrays
from run_phase200_training import live_guard, state_arrays
from run_phase201_foundation import assets, real, synthetic


def jobs(phase):
    if phase == "226":
        matched = [dict(kind="integrated", workload="4096x256x256", density="s.035", mode=mode,
                     block=0, seed=20106, gpu_ceiling=35, n=4096, w=256, h=256,
                     footprint=.035, steps=40) for mode in ("native", "candidate")]
        return matched + [dict(kind="integrated", workload="50000x512x512", density="s.018",
                               mode="candidate", block=1, seed=20109, gpu_ceiling=35,
                               n=50000, w=512, h=512, footprint=.018, steps=10)]
    modes = ("candidate",) if phase == "228" else ("native", "candidate")
    return [dict(kind="real", workload=name, density="fixed", mode=mode, block=i,
                 seed=20401+i, n=2048, w=128, h=96, steps=900 if phase=="228" else 600,
                 gpu_ceiling=35, asset_sha=assets(name)[0], initializer="native")
            for i,name in enumerate(("fern","bonsai"))
            for mode in (modes if i==0 else tuple(reversed(modes)))]


def recovery(mx, np, session, identity, camera, target):
    cls = type(session)
    with TemporaryDirectory(prefix="splat-phase228-") as directory:
        path = Path(directory)/"checkpoint.npz"
        start = perf_counter()
        session.save(path)
        save_ms = (perf_counter()-start)*1000
        start = perf_counter()
        restored = cls.load(path, identity)
        mx.eval(state_arrays(restored))
        load_ms = (perf_counter()-start)*1000
        assert restored.steps == session.steps
        for a,b in zip(state_arrays(session),state_arrays(restored)):
            np.testing.assert_array_equal(np.asarray(a),np.asarray(b))
        try:
            cls.load(path,identity+"-wrong")
        except ValueError:
            pass
        else:
            raise AssertionError("Incorrect identity accepted")
        # Test rollback at a live checkpoint using a nonfinite proposed update.
        before = digest_arrays(np,state_arrays(restored))
        try:
            restored.step(mx.full(target.shape,float("nan"),dtype=target.dtype),camera)
        except FloatingPointError:
            pass
        else:
            raise AssertionError("Nonfinite update accepted")
        assert restored.steps == session.steps
        assert digest_arrays(np,state_arrays(restored)) == before
        step = session.steps
        loss, image, _ = session.step(target,camera)
        resume_loss, resume_image, _ = restored.step(target,camera)
        np.testing.assert_array_equal(np.asarray(image),np.asarray(resume_image))
        np.testing.assert_allclose(np.asarray(loss),np.asarray(resume_loss),atol=1e-7,rtol=1e-6)
        error = 0.0
        for a,b in zip(state_arrays(session),state_arrays(restored)):
            x,y=np.asarray(a),np.asarray(b)
            np.testing.assert_allclose(x,y,atol=5e-6,rtol=2e-4)
            error=max(error,float(np.max(np.abs(x-y))))
        return restored, dict(step=step,save_ms=save_ms,load_ms=load_ms,
                              roundtrip_exact=True,next_rgb_exact=True,rollback_exact=True,
                              next_state_max_abs=error,bytes=path.stat().st_size)


def run(mx,np,job):
    from mlx_gs.training.adaptive_session import AdaptiveSession
    from mlx_gs.training.bounded_tiles import render as bounded
    from mlx_gs.training.differentiable import loss_for, render as native
    from mlx_gs.training.losses import ssim
    from mlx_gs.training.training_session import Session

    if job["kind"]=="real":
        params, cameras, targets, asset = real(mx,np,dict(job,mode=job["initializer"]))
        held = [i for i in range(len(cameras)) if i%4==3]
    else:
        params,cameras,_,asset=synthetic(mx,np,job)
        targets=[mx.full((job["h"],job["w"],3),.19,dtype=mx.float32) for _ in cameras]
        held=[len(cameras)-1]
    train=[i for i in range(len(cameras)) if i not in held]
    identity=digest_arrays(np,[*params.values(),*targets,*[c.W2C for c in cameras]])
    candidate=job["mode"]=="candidate"
    session=(AdaptiveSession if candidate else Session)(params,identity)
    renderer=bounded if candidate else native

    def quality():
        values=[]
        for camera,target in zip(cameras,targets):
            image=renderer(session.params,camera)
            metrics=(loss_for(image,target),mx.mean(mx.square(image-target)),ssim(image[None],target[None]))
            mx.eval(metrics)
            loss,mse,sim=(float(x.item()) for x in metrics)
            values.append(dict(loss=loss,psnr=-10*np.log10(max(mse,1e-10)),ssim=sim))
        return {name:{key:float(np.mean([values[i][key] for i in group])) for key in values[0]}
                for name,group in (("train",train),("held",held))}

    initial=quality()
    initial_rgb_sha=digest_arrays(np,[renderer(params,c) for c in cameras])
    steps,curve,recoveries=[],[],[]
    start=perf_counter()
    for i in range(job["steps"]):
        j=train[i%len(train)]
        tick=perf_counter()
        if job["steps"]==900 and i in (300,600):
            session,proof=recovery(mx,np,session,identity,cameras[j],targets[j])
            recoveries.append(proof)
            loss=None
        else:
            loss,_,_=session.step(targets[j],cameras[j])
        steps.append(dict(step=i+1,ms=(perf_counter()-tick)*1000,view=j,memory=memory(mx),
                          loss=None if loss is None else float(loss.item())))
        if (i+1)%60==0:
            live_guard()
            curve.append(dict(step=i+1,elapsed_ms=(perf_counter()-start)*1000,quality=quality()))
    elapsed=(perf_counter()-start)*1000
    final=quality()
    return dict(initial=initial,final=final,curve=curve,recovery=recoveries,steps=steps,
                elapsed_ms=elapsed,identity=identity,initial_rgb_sha=initial_rgb_sha,asset=asset,
                memory_free_end=memory_pressure_gate(),state_sha=digest_arrays(np,state_arrays(session)))


def worker(args, phase):
    require_inherited_lease()
    sys.path.insert(0,str(ROOT))
    import mlx.core as mx
    import numpy as np
    job=json.loads(args.worker)
    if job not in jobs(phase):
        raise ValueError("Unexpected integration worker")
    mx.set_cache_limit(6*2**30)
    result=run(mx,np,job)
    write_report(args.out,dict(status="PASS",job=job,invariants=invariants(),runtime=metadata(),
        dependency_inventory_sha=hash_inventory(inventory()),result=result,
        output_checksums={k:result[k] for k in ("initial_rgb_sha","state_sha")}))
    return 0


def summarize(rows,phase):
    trials={}
    for row in indexed(rows,jobs(phase)).values():
        j,r=row["job"],row["result"]
        paired=trials.setdefault(j["workload"],{})
        paired[j["mode"]]=dict(initial=r["initial"],final=r["final"],curve=r["curve"],
            recovery=r["recovery"],elapsed_ms=r["elapsed_ms"],identity=r["identity"],
            initial_rgb_sha=r["initial_rgb_sha"],warm_ms=median(x["ms"] for x in r["steps"][2:] if x["loss"] is not None),
            peak_bytes=max(x["memory"]["peak"] for x in r["steps"]))
        if phase=="228" and len(r["recovery"])!=2:
            raise AssertionError("Missing in-run recovery")
    for pair in trials.values():
        if len(pair)==2:
            a,b=pair["native"],pair["candidate"]
            for key in ("identity","initial_rgb_sha"):
                if a[key]!=b[key]:
                    raise AssertionError("Matched setup differs: "+key)
            pair["comparison"]=dict(warm_speedup=a["warm_ms"]/b["warm_ms"],
                elapsed_speedup=a["elapsed_ms"]/b["elapsed_ms"],
                held_psnr_delta=b["final"]["held"]["psnr"]-a["final"]["held"]["psnr"])
    return trials


if __name__=="__main__":
    p=parser()
    p.add_argument("--stage",choices=("226","227","228"),required=False)
    args=p.parse_args()
    phase=args.stage
    if args.worker:
        job=json.loads(args.worker)
        phase="226" if job["kind"]=="integrated" else "228" if job["steps"]==900 else "227"
    if phase is None:
        p.error("--stage is required for a campaign")
    sources=("phase191_training_lease.py","run_phase201_foundation.py","run_phase192_training.py",
             "run_phase200_training.py","phase199_real_training_inputs.py","phase166_scene_inputs.py",
             *("../../../../mlx_gs/"+s for s in ("training/adaptive_session.py","training/bounded_tiles.py",
               "training/separable_loss.py","training/training_session.py","training/differentiable.py",
               "training/losses.py","renderer/projected_metal.py","renderer/projection.py",
               "renderer/rasterizer.py","renderer/renderer.py","core/gaussians.py")))
    sys.exit(worker(args,phase) if args.worker else run_campaign(args,phase,Path(__file__).name,jobs,summarize,sources))
