"""Qualify repeated population edits, matched real quality and recovery."""
from dataclasses import asdict
import json
from pathlib import Path
from statistics import median
import sys
from tempfile import mkdtemp, TemporaryDirectory
from time import perf_counter

from phase138_checkpoint import hash_inventory
from phase140_gpu_lease import require_inherited_lease
from phase147_evidence import indexed
from qualification_common import ROOT,digest,invariants,inventory,memory_pressure_gate,metadata,write_report
from run_phase164_dense import memory,parser
from run_phase192_training import digest_arrays
from run_phase200_training import live_guard,state_arrays
from run_phase231_foundation import campaign,real,scene_job
from run_phase201_foundation import synthetic


def jobs(phase):
    if phase=="256":
        return [dict(stage=phase,mode="contract",kind="synthetic",workload="population",density="bounded",
                     block=0,n=128,w=48,h=36,seed=25601,gpu_ceiling=35,footprint=.06),
                dict(stage=phase,mode="capacity",kind="synthetic",workload="population",density="large",
                     block=1,n=10000,w=256,h=256,seed=20107,gpu_ceiling=35,footprint=.035)]
    return [scene_job(phase,s,m,i,4096,256,192,20,840 if phase=="258" else 600)
            for i,s in enumerate(("fern","bonsai"))
            for m in (("dynamic",) if phase=="258" else
                      ("fixed","dynamic") if i==0 else ("dynamic","fixed"))]


def state(session):
    return [*state_arrays(session),session.ids,session.parents,session.score,session.observations]


def exact_state(mx,np,a,b):
    assert (a.steps,a.edits,a.next_id,a.sampler_order,a.policy,a.rng.bit_generator.state)==(
        b.steps,b.edits,b.next_id,b.sampler_order,b.policy,b.rng.bit_generator.state)
    for x,y in zip(state(a),state(b)):
        np.testing.assert_array_equal(np.asarray(x),np.asarray(y))


class InjectedError(Exception):
    pass


def reject(*_):
    raise InjectedError("controlled failure after state materialization")


def transactional(mx,np,job):
    from mlx_gs.training.adaptive_session import AdaptiveSession
    from mlx_gs.training.practical_session import PopulationPolicy,PracticalSession
    params,cameras,_,_=synthetic(mx,np,job)
    target=mx.full((job["h"],job["w"],3),.19,dtype=mx.float32)
    fixed=AdaptiveSession(params,"qualification")
    session=PracticalSession(params,"qualification",PopulationPolicy(growth=0,min_points=100),[0,1],job["seed"])
    loss1,rgb1,_=fixed.step(target,cameras[0])
    loss2,rgb2,_=session.step(target,cameras[0])
    np.testing.assert_array_equal(np.asarray(rgb1),np.asarray(rgb2))
    np.testing.assert_allclose(np.asarray(loss1),np.asarray(loss2),atol=1e-7,rtol=1e-6)
    for a,b in zip(state_arrays(fixed),state_arrays(session)):
        np.testing.assert_allclose(np.asarray(a),np.asarray(b),atol=5e-6,rtol=2e-4)

    old=digest_arrays(np,state(session))
    rng=session.rng.bit_generator.state
    try:
        session.apply_edit([1],[3],[5],validate=reject)
    except InjectedError:
        pass
    else:
        raise AssertionError("Injected population error was ignored")
    assert old==digest_arrays(np,state(session)) and rng==session.rng.bit_generator.state
    for args in (([1],[1],[]),([600],[],[]),([],[],list(range(128))),([1.0],[],[])):
        try:
            session.apply_edit(*args)
        except ValueError:
            pass
        else:
            raise AssertionError("Unexpected edit was accepted")

    events=[]
    for offset in (0,6,12):
        saved={name:{k:np.asarray(a) for k,a in opt.state[name].items()}
               for name,opt in session.optimizers.items()}
        ids=session.ids.copy()
        rng=session.rng.bit_generator.state
        tick=perf_counter()
        ev=session.apply_edit([offset+1],[offset+3],[offset+5])
        ev["ms"]=(perf_counter()-tick)*1000
        keep=np.delete(np.arange(len(ids)),[offset+3,offset+5])
        np.testing.assert_array_equal(session.ids[:len(keep)],ids[keep])
        np.testing.assert_array_equal(session.parents[len(keep):],ids[[offset+1,offset+3,offset+3]])
        for name,opt in session.optimizers.items():
            for key,a in opt.state[name].items():
                values=np.asarray(a)
                np.testing.assert_array_equal(values[:len(keep)],saved[name][key][keep])
                assert not values[len(keep):].any()
        assert session.rng.bit_generator.state!=rng
        events.append(ev)
        session.step(target,cameras[session.next_view()])

    with TemporaryDirectory(prefix="splat-population-contract-") as d:
        path=Path(d)/"dynamic.bin"
        session.save(path)
        reopened=PracticalSession.load(path,session.identity)
        exact_state(mx,np,session,reopened)
        for instance in (session,reopened):
            instance.apply_edit([], [5], [])
        exact_state(mx,np,session,reopened)
    return dict(events=events,rgb_sha=digest_arrays(np,[rgb1]),state_sha=digest_arrays(np,state(session)),
                roundtrip_exact=True,post_restore_split_exact=True,injected_rollback_exact=True,memory=memory(mx))


def recover(mx,np,session,camera,target,path):
    from mlx_gs.training.practical_session import PracticalSession
    tick=perf_counter()
    session.save(path)
    save_ms=(perf_counter()-tick)*1000
    tick=perf_counter()
    restored=PracticalSession.load(path,session.identity)
    mx.eval(state_arrays(restored),restored.score,restored.observations)
    load_ms=(perf_counter()-tick)*1000
    exact_state(mx,np,session,restored)
    saved_iteration=session.steps
    assert session.next_view()==restored.next_view()
    result=[]
    for instance in (session,restored):
        result.append(instance.step(target,camera))
    np.testing.assert_array_equal(np.asarray(result[0][1]),np.asarray(result[1][1]))
    max_delta=0.
    for x,y in zip(state(session),state(restored)):
        a,b=np.asarray(x),np.asarray(y)
        if a.dtype.kind in "iu":
            np.testing.assert_array_equal(a,b)
        else:
            np.testing.assert_allclose(a,b,atol=8e-6,rtol=3e-4)
            max_delta=max(max_delta,float(np.max(np.abs(a-b))))
    return restored,result[1],dict(step=saved_iteration,save_ms=save_ms,load_ms=load_ms,
        checkpoint_bytes=path.stat().st_size,checkpoint_sha=digest(path),stored_tensors_exact=True,
        next_rgb_exact=True,next_state_max_abs=max_delta)


def capacity(mx,np,job):
    from mlx_gs.training.practical_session import PopulationPolicy,PracticalSession
    params,cameras,_,_=synthetic(mx,np,job)
    target=mx.full((job["h"],job["w"],3),.19,dtype=mx.float32)
    policy=PopulationPolicy(growth=0,max_points=job["n"])
    session=PracticalSession(params,"capacity-256",policy,[0,1,2],job["seed"])
    sampled=[]
    for _ in range(16):
        tick=perf_counter()
        loss,_,_=session.step(target,cameras[session.next_view()])
        sampled.append(dict(ms=(perf_counter()-tick)*1000,loss=float(loss.item()),memory=memory(mx)))
    with TemporaryDirectory(prefix="splat-capacity-256-") as directory:
        camera=cameras[session.next_view()]
        session,(_,image,_),proof=recover(mx,np,session,camera,target,Path(directory)/"capacity.splat")
    return dict(population=job["n"],trained_steps=session.steps,samples=sampled,recovery=proof,
                state_sha=digest_arrays(np,state(session)),rgb_sha=digest_arrays(np,[image]),thermal=live_guard())


def scenes(mx,np,job):
    from PIL import Image
    from mlx_gs.training.adaptive_session import AdaptiveSession
    from mlx_gs.training.bounded_tiles import render
    from mlx_gs.training.differentiable import loss_for
    from mlx_gs.training.losses import ssim
    from mlx_gs.training.practical_session import PopulationPolicy,PracticalSession

    params,cameras,targets,asset=real(mx,np,dict(job,mode=job["initializer"]))
    held=[i for i in range(len(cameras)) if i%4==3]
    train=[i for i in range(len(cameras)) if i not in held]
    ident=digest_arrays(np,[*params.values(),*targets,*[c.W2C for c in cameras]])
    dynamic=job["mode"]=="dynamic"
    policy=PopulationPolicy(max_points=6144)
    session=PracticalSession(params,ident,policy,train,job["seed"]) if dynamic else AdaptiveSession(params,ident)
    private=Path(mkdtemp(prefix=f"splat-phase{job['stage']}-{job['workload']}-{job['mode']}-"))
    print("PRIVATE_OUTPUT",private,flush=True)

    def quality():
        metrics=[]
        for camera,target in zip(cameras,targets):
            im=render(session.params,camera)
            values=loss_for(im,target),mx.mean(mx.square(im-target)),ssim(im[None],target[None])
            mx.eval(values)
            loss,mse,similarity=(float(value.item()) for value in values)
            metrics.append((loss,-10*np.log10(max(mse,1e-10)),similarity))
        return {key:{m:float(v) for m,v in zip(("loss","psnr","ssim"),np.mean([metrics[i] for i in group],axis=0))}
                for key,group in (("train",train),("held",held))}

    initial=quality()
    initial_sha=digest_arrays(np,[render(session.params,c) for c in cameras])
    curve,steps,events,recoveries=[],[],[],[]
    tick=perf_counter()
    for i in range(job["steps"]):
        v=session.next_view() if dynamic else train[i%len(train)]
        t=perf_counter()
        if job["stage"]=="258" and i in (241,481):
            path=private/f"iteration_{i}.splat"
            session,row,receipt=recover(mx,np,session,cameras[v],targets[v],path)
            recoveries.append(receipt)
        else:
            row=session.step(targets[v],cameras[v])
        steps.append(dict(step=i+1,view=v,ms=(perf_counter()-t)*1000,loss=float(row[0].item()),
                          population=len(session.params["means"]),memory=memory(mx)))
        if dynamic and session.last_edit and session.last_edit["step"]==i+1:
            events.append(session.last_edit)
        if (i+1)%60==0:
            thermal=live_guard()
            curve.append(dict(step=i+1,ms=(perf_counter()-tick)*1000,quality=quality(),thermal=thermal))
    elapsed=(perf_counter()-tick)*1000
    if job["stage"]=="258":
        session.save(private/"final.splat")
    preview=[]
    for i in (held[0],held[len(held)//2],held[-1]):
        got=np.asarray(render(session.params,cameras[i]))
        target=np.asarray(targets[i])
        preview.append(np.concatenate((target,got),axis=1))
    img=np.rint(np.clip(np.concatenate(preview,axis=0),0,1)*255).astype(np.uint8)
    Image.fromarray(img).save(private/"heldout.png")

    if dynamic and len(events)<2:
        raise AssertionError("Repeated edits were not exercised")
    return dict(initial=initial,final=curve[-1]["quality"],curve=curve,steps=steps,events=events,
                recovery=recoveries,elapsed_ms=elapsed,asset=asset,identity=ident,initial_rgb_sha=initial_sha,
                state_sha=digest_arrays(np,state(session) if dynamic else state_arrays(session)),
                policy=asdict(policy) if dynamic else None,preview_sha=digest_arrays(np,[img]),
                memory_free_end=memory_pressure_gate())


def worker(args):
    require_inherited_lease()
    sys.path.insert(0,str(ROOT))
    import mlx.core as mx
    import numpy as np
    job=json.loads(args.worker)
    if job not in jobs(job["stage"]):
        raise ValueError("Unexpected practical training trial")
    mx.set_cache_limit(6*2**30)
    if job["mode"]=="contract":
        r=transactional(mx,np,job)
    elif job["mode"]=="capacity":
        r=capacity(mx,np,job)
    else:
        r=scenes(mx,np,job)
    checksums={k:r[k] for k in ("state_sha","rgb_sha","initial_rgb_sha","preview_sha") if k in r}
    write_report(args.out,dict(status="PASS",job=job,invariants=invariants(),runtime=metadata(),
        dependency_inventory_sha=hash_inventory(inventory()),result=r,output_checksums=checksums))
    return 0


def summarize(rows,phase):
    matrix=[]
    baseline={}
    for row in indexed(rows,jobs(phase)).values():
        j,r=row["job"],row["result"]
        if phase=="256":
            matrix.append(dict(job=j,result=r))
            continue
        identity=(r["identity"],r["initial_rgb_sha"])
        if baseline.setdefault(j["workload"],identity)!=identity:
            raise ValueError("Matched practical starts differ")
        steps=r["steps"]
        matrix.append(dict(job=j,initial=r["initial"],final=r["final"],elapsed_ms=r["elapsed_ms"],
                           warm_ms=median(s["ms"] for s in steps[2:]),peak=max(s["memory"]["peak"] for s in steps),
                           final_population=steps[-1]["population"],events=r["events"],recovery=r["recovery"],
                           curve=r["curve"]))
    return matrix


if __name__=="__main__":
    p=parser()
    p.add_argument("--stage",choices=("256","257","258"))
    args=p.parse_args()
    if args.worker:
        sys.exit(worker(args))
    if args.stage is None:
        p.error("--stage is required")
    extra=("run_phase231_foundation.py","../../../../mlx_gs/training/practical_checkpoint.py",
           "../../../../mlx_gs/training/practical_session.py")
    sys.exit(campaign(args,args.stage,Path(__file__).name,jobs,summarize,extra))
