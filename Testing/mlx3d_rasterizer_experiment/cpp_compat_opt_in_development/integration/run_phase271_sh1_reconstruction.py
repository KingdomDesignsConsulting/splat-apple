"""Measure SH1 on matched development scenes and test its experimental checkpoint."""
import json
from pathlib import Path
from statistics import median
import sys
from time import perf_counter
from unittest.mock import patch

from phase138_checkpoint import hash_inventory
from phase140_gpu_lease import require_inherited_lease
from phase147_evidence import indexed
from qualification_common import ROOT, digest, invariants, inventory, metadata, write_report
from run_phase164_dense import memory, parser
from run_phase192_training import digest_arrays
from run_phase200_training import live_guard
from run_phase231_foundation import campaign, frame_identity, real, scene_job
from run_phase256_practical import exact_state, state
from run_phase261_integrated import SOURCES


def jobs(stage):
    blocks=1 if stage=="271" else 2
    steps=300 if stage=="271" else 600
    rows=[]
    for scene_id,scene in enumerate(("fern","bonsai")):
        for block in range(blocks):
            order=("sh0","sh1") if (scene_id+block)%2==0 else ("sh1","sh0")
            for mode in order:
                job=scene_job(stage,scene,mode,block,4096,256,192,20,steps)
                rows.append(dict(job,seed=job["seed"]+block))
    return rows


def qualify(mx,np,job,path):
    from mlx_gs.training import adaptive_session, sh1_checkpoint
    from mlx_gs.training.bounded_tiles import render
    from mlx_gs.training.losses import ssim
    from mlx_gs.training.practical_session import PopulationPolicy, PracticalSession
    from mlx_gs.training.sh1_appearance import render_sh1

    params,cameras,targets,_=real(mx,np,dict(job,mode=job["initializer"]))
    identity=digest_arrays(np,[*params.values(),*targets,*[item.W2C for item in cameras]])
    if job["mode"]=="sh1":
        coefficients=mx.concatenate((params["sh_coeffs"],mx.zeros((job["n"],3,3),dtype=mx.float32)),axis=1)
        params=dict(params,sh_coeffs=coefficients)
        raster=render_sh1
    else:
        raster=render
    initial_hash=digest_arrays(np,[raster(params,camera) for camera in cameras])
    held=[i for i in range(len(cameras)) if i%4==3]
    train=[i for i in range(len(cameras)) if i not in held]
    session=PracticalSession(params,identity,PopulationPolicy(max_points=6144),train,job["seed"])

    def evaluate():
        values=[]
        for i in held:
            rgb=raster(session.params,cameras[i])
            mse=mx.mean(mx.square(rgb-targets[i]))
            similarity=ssim(rgb[None],targets[i][None])
            mx.eval(mse,similarity)
            values.append((-10*np.log10(max(float(mse.item()),1e-10)),float(similarity.item())))
        return dict(zip(("psnr","ssim"),map(float,np.mean(values,axis=0))))

    steps,events,curve=[],[],[]
    initial=evaluate()
    live_guard()
    start=perf_counter()
    with patch.object(adaptive_session,"render",raster):
        for _ in range(job["steps"]):
            tick=perf_counter()
            index=session.next_view()
            loss,*_=session.step(targets[index],cameras[index])
            steps.append(dict(ms=(perf_counter()-tick)*1000,loss=float(loss.item()),memory=memory(mx)))
            if session.last_edit and session.last_edit["step"]==session.steps:
                events.append(session.last_edit)
            if session.steps%60==0:
                live_guard()
                tick=(perf_counter()-start)*1000
                curve.append(dict(step=session.steps,observed_ms=tick,held=evaluate()))
        elapsed=(perf_counter()-start)*1000
        tick=perf_counter()
        if job["mode"]=="sh1":
            sh1_checkpoint.save(path,session)
            saved=(perf_counter()-tick)*1000
            tick=perf_counter()
            reopened=sh1_checkpoint.load(path,identity)
        else:
            session.save(path)
            saved=(perf_counter()-tick)*1000
            tick=perf_counter()
            reopened=PracticalSession.load(path,identity)
        exact_state(mx,np,session,reopened)
        restored=(perf_counter()-tick)*1000
        index=session.next_view()
        observations=[item.step(targets[index],cameras[index]) for item in (session,reopened)]
        np.testing.assert_array_equal(np.asarray(observations[0][1]),np.asarray(observations[1][1]))
        max_delta=0.
        for a,b in zip(state(session),state(reopened)):
            a,b=np.asarray(a),np.asarray(b)
            if a.dtype.kind in "ui":
                np.testing.assert_array_equal(a,b)
            else:
                np.testing.assert_allclose(a,b,atol=8e-6,rtol=3e-4)
                max_delta=max(max_delta,float(np.max(np.abs(a-b))))
    degree_one_peak=float(mx.max(mx.abs(session.params["sh_coeffs"][:,1:,:])).item()) if job["mode"]=="sh1" else 0.
    return dict(identity=identity,initial_rgb_sha=initial_hash,initial=initial,final=curve[-1]["held"],
        curve=curve,elapsed_ms=elapsed,warm_ms=median(row["ms"] for row in steps[2:]),
        peak=max(row["memory"]["peak"] for row in steps),events=events,
        sh1_coefficient_peak=degree_one_peak,population=len(session.ids),state_sha=digest_arrays(np,state(session)),
        recovery=dict(exact_stored=True,exact_next_rgb=True,next_delta=max_delta,bytes=path.stat().st_size,
                      checkpoint_sha=digest(path),save_ms=saved,verified_restore_ms=restored))


def worker(args):
    require_inherited_lease()
    sys.path.insert(0,str(ROOT))
    import mlx.core as mx
    import numpy as np
    job=json.loads(args.worker)
    if job["stage"] not in ("271","287") or job not in jobs(job["stage"]):
        raise ValueError("Invalid appearance worker")
    if frame_identity(job["workload"],job["views"])[0]!=job["asset_sha"]:
        raise ValueError("Appearance fixture changed")
    mx.set_cache_limit(6*2**30)
    result=qualify(mx,np,job,args.out.with_suffix(".private.splat"))
    write_report(args.out,dict(status="PASS",job=job,invariants=invariants(),runtime=metadata(),
        dependency_inventory_sha=hash_inventory(inventory()),result=result,
        output_checksums={k:result[k] for k in ("state_sha","initial_rgb_sha")}))
    return 0


def summarize(rows,stage):
    checked={}
    result=[]
    for row in indexed(rows,jobs(stage)).values():
        j,r=row["job"],row["result"]
        key=(j["workload"],j["block"])
        i=(r["identity"],r["initial_rgb_sha"])
        if checked.setdefault(key,i)!=i:
            raise ValueError("Matched SH0 and zero-initialized SH1 do not start identically")
        result.append(dict(job=j,result=r))
    return result


if __name__=="__main__":
    cli=parser()
    cli.add_argument("--stage",choices=("271","287"),default="271")
    args=cli.parse_args()
    sys.exit(worker(args) if args.worker else campaign(args,args.stage,Path(__file__).name,jobs,summarize,
        (*SOURCES,"../../../../mlx_gs/training/sh1_appearance.py","../../../../mlx_gs/training/sh1_checkpoint.py")))
