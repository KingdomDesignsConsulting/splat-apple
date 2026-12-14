"""571–580 CPU Flight variants. No raw/development/final image reader.
Modes:
    --stage test --out NEW
    --stage moments --scene room|kitchen --out NEW
    --stage density|direction --scene ... --input MOMENTS --pin SHA256 --out NEW
The starting model has seen all 255 training cameras. Only the post-fit reserves
51 training cameras for scoring. This is not evidence of novel-view quality.
"""
import os
for key in ("VECLIB_MAXIMUM_THREADS","OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[key] = "1"
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import resource
import shutil
import time

HERE = Path(__file__).resolve().parent
FLIGHT = HERE.parent/"Flight"
sys.path.insert(0, str(FLIGHT))
import fit
from fit import check, digest
import ablate
import numpy as np
from PIL import Image

BASE = fit.DATA/"phase501-refine-20261214-201332"
PIN = "c2c4b9fc9151e8c5f08fc5c95628c344d48b2878e2746b67520daab4ba1287c5"
HELD = np.arange(2,255,5)
FIT = np.random.default_rng(20402).permutation(np.delete(np.arange(255),HELD))
LOCAL = 330000
CAP = 8192
N = 350000


def sources():
    src = [HERE/"variants.py",HERE/"moments.cpp"]+[FLIGHT/name for name in
            ("fit.py","learn.cpp","cpu.cpp","diagnose.py","reference.py","ablate.py")]
    hashes = {f.name:digest(f) for f in src}
    check(hashes["learn.cpp"]=="216474e8cc7cdb65a5ab364c92c3adeb5d05a1fe0ed9a61a6a7398779c0652e5"
          and hashes["cpu.cpp"]=="2732c053aed791f4685b090c8c9f26fc89656ea780c2d2361b5d5ebdef8f5326"
          and hashes["ablate.py"]=="d128f303e829390fdd31105cd5cb2495f2ffa968659c6aabb7e76c13900eb38d"
          and hashes["fit.py"]=="7a4280f54bbcf5ec0760a1a0c0fa757130516397cb5c2a2316a3f9a22e97c3f0",
          "Frozen learner, renderer or input reader changed")
    return hashes


def verified(path, pin):
    check(path.is_file() and not path.is_symlink() and digest(path)==pin,"Changed "+str(path))
    return json.loads(path.read_bytes())


def load(scene):
    report=verified(BASE/"report.json",PIN)
    info,=[x for x in report["scenes"] if x["scene"]==scene]
    src=BASE/(scene+".bin")
    check(digest(src)==info["binary"] and src.stat().st_size==64*N,"Bad model")
    points=np.fromfile(src,"<f4").reshape(N,16)
    camera=verified(BASE/(scene+".json"),info["cameras"])
    _,_,poses,_,frames=fit.load(scene,True)
    check(poses.tolist()==camera["poses"] and len(frames)==255,"Changed optical target")
    h,w=frames.shape[1:3]
    scale=384/w
    poses[:,12:14]*=scale
    poses[:,14:16]=(poses[:,14:16]+.5)*scale-.5
    if w!=384:
        frames=np.stack([np.asarray(Image.fromarray(f).resize((384,round(h*scale)), Image.Resampling.LANCZOS))
                         for f in frames])
    return points,poses,frames,info["binary"]


def compile_cpp(out, stats):
    src = HERE/"moments.cpp" if stats else FLIGHT/"learn.cpp"
    exe=out/src.stem
    command=["/usr/bin/clang++","-std=c++17","-O3","-I",str(FLIGHT),str(src),"-o",str(exe)]
    subprocess.run(command,check=True,timeout=60)
    return exe


def stream(exe, points, poses, frames, order, path, stats):
    h,w=frames.shape[1:3]
    header=[len(points),w,h,len(order)] + ([] if stats else [5])
    start=time.monotonic()
    with path.open("xb") as dst, subprocess.Popen([str(exe)],stdin=subprocess.PIPE,stdout=dst) as p:
        p.stdin.write(np.array(header,"<i4").tobytes())
        p.stdin.write(points.astype("<f4",copy=False).tobytes())
        for i in order:
            pose=poses[i].astype("<f4")
            if stats:
                p.stdin.write(pose[9:12].tobytes())
            p.stdin.write(pose.tobytes())
            p.stdin.write((frames[i].astype("<f4")/255).tobytes())
        p.stdin.close()
        check(p.wait(timeout=120)==0,"CPU fit failed")
    elapsed=time.monotonic()-start
    check(path.stat().st_size==len(points)*(240 if stats else 64),"Wrong result bytes")
    data=np.fromfile(path,"<f8" if stats else "<f4").reshape(len(points),-1)
    check(np.isfinite(data).all(),"Nonfinite result")
    if not stats:
        check(np.array_equal(data[:,:3],points[:,:3]),"Positions changed")
    return data,dict(file=path.name,seconds=elapsed,sha256=digest(path),rows=len(points))


def tensor(points):
    return points[:,[[8,12,13],[12,9,14],[13,14,10]]].astype(float)


def split(data,m,local=LOCAL,cap=CAP):
    # Consecutive order by evidence, breaking ties by original row index.
    w,views=m[:local,0],m[:local,29]
    weak=np.flatnonzero((w<.02)&(views<2))
    weak=weak[np.argsort(w[weak],kind="stable")]
    valid=np.flatnonzero((views>=6)&(w>=1)&(data[:local,7]>=.03)&(m[:local,28]>0))
    priority=m[valid,28]*np.sqrt(data[valid,8:11].max(1))
    parents=valid[np.argsort(-priority,kind="stable")]
    k=min(len(weak),len(parents),cap)
    check(k>0,"No admissible splits")
    parents,weak=parents[:k],weak[:k]
    out=data.copy()
    x=data[parents,:3].astype(float)
    cov=tensor(data[parents])
    # Factor along the largest diagonal axis. This subtracts a rank-one PSD
    # term and preserves the equal-mixture spatial mean and covariance.
    axis=np.argmax(cov.diagonal(axis1=1,axis2=2),axis=1)
    v=cov[np.arange(k),axis,:]
    delta=.6*v/np.sqrt(v[np.arange(k),axis,None])
    reduced=cov-delta[:,:,None]*delta[:,None,:]
    child=data[parents].copy()
    child[:,8:11]=reduced.diagonal(axis1=1,axis2=2)
    child[:,12:15]=reduced[:,[0,0,1],[1,2,2]]
    child[:,7]=1-np.sqrt(1-child[:,7])
    out[parents]=out[weak]=child
    out[parents,:3]=x-delta
    out[weak,:3]=x+delta
    check(np.array_equal(out[local:],data[local:]) and np.isfinite(out).all()
          and (np.linalg.eigvalsh(tensor(out[parents]))>0).all(),"Invalid split")
    offsets=np.stack([out[j,:3].astype(float)-x for j in (parents,weak)])
    mixture=tensor(out[parents])+(offsets[:,:,:,None]*offsets[:,:,None,:]).mean(0)
    error=np.max(abs(mixture-cov),axis=(1,2))/np.max(abs(cov),axis=(1,2))
    check(error.max()<.01 and abs(offsets.mean(0)).max()<1e-6,"Moment drift")
    return out,dict(count=k,weak_available=len(w[ (w<.02)&(views<2) ]),eligible=len(valid),
                    max_cov_relative=float(error.max()),parents=parents.tolist(),pruned=weak.tolist())


def sidecars(m):
    # Per-view target is minus RGB gradient / accumulated visibility. The
    # ridge prior shrinks angular coefficients more than the constant term.
    gram=m[:,:16].reshape(-1,4,4)
    rhs=m[:,16:28].reshape(-1,4,3)
    check(np.array_equal(gram,gram.transpose(0,2,1)), "Asymmetric Gram")
    valid=(m[:,29]>=6)&(m[:,0]>=1)
    w=m[valid,0]
    prior=np.diag([.04,.16,.16,.16])[None]*w[:,None,None]+np.eye(4)[None]*.05
    constant=np.zeros((len(m),4,3),"<f4")
    linear=np.zeros_like(constant)
    constant[valid,0]=rhs[valid,0]/(w+prior[:,0,0])[:,None]
    linear[valid]=np.linalg.solve(gram[valid]+prior,rhs[valid])
    for arr in (constant,linear):
        arr*=.9
        check(np.isfinite(arr).all(),"Bad sidecar")
    return constant,linear,int(valid.sum())


def tint(data, side, eye):
    direction=eye-data[:,:3]
    direction/=np.maximum(1e-12,np.linalg.norm(direction,axis=1,keepdims=True))
    delta=side[:,0]+np.einsum("ni,nij->nj",direction,side[:,1:])
    out=data.copy()
    out[:,4:7]=np.clip(out[:,4:7]+np.clip(delta,-.16,.16),0,1)
    return out


def score(exe, poses, frames, models):
    start=time.monotonic()
    h,w=frames.shape[1:3]
    scores=[]
    for i in HELD:
        pose=poses[i]
        target=frames[i]
        results={}
        for name,(data,side) in models.items():
            pts=data if side is None else tint(data,side,pose[9:12])
            img,coverage=ablate.raster(exe,pts,w,h,pose[:9].reshape(3,3),pose[9:12],pose[12:])
            error=(img.astype(float)-target)/255.
            y=error@np.array([.2126,.7152,.0722])
            edge=(np.mean(np.diff(y,axis=0)**2)+np.mean(np.diff(y,axis=1)**2))/2
            mse=float(np.mean(error*error))
            results[name]=dict(mse=mse,edge_mse=float(edge),
                               ssim=ablate.ref.metrics(img,target)["ssim"],**coverage,
                               pixels=hashlib.sha256(img.tobytes()).hexdigest())
        scores.append(dict(camera=int(i),models=results))
        if len(scores)%10==0:
            print("score",len(scores),round(time.monotonic()-start,2),flush=True)
    summaries={}
    for name in models:
        rows=[r["models"][name] for r in scores]
        summaries[name]=dict(psnr=float(-10*np.log10(np.mean([r["mse"] for r in rows]))),
                             ssim=float(np.mean([r["ssim"] for r in rows])),
                             edge=float(np.sqrt(np.mean([r["edge_mse"] for r in rows]))),
                             coverage=float(np.mean([r["coverage"] for r in rows])),
                             min_scale=min(r["clip_scale"] for r in rows))
    tests={}
    c=summaries["candidate"]
    for name in ("base","control"):
        a=summaries[name]
        wins=sum(r["models"][name]["mse"]>r["models"]["candidate"]["mse"] for r in scores)
        gain=c["psnr"]-a["psnr"]
        ratio=c["edge"]/a["edge"]
        tests[name]=dict(wins=wins,gain_db=gain,edge_ratio=ratio,ssim_change=c["ssim"]-a["ssim"],
                         accepted=wins>=30 and gain>=.1 and c["ssim"]>=a["ssim"] and ratio<=1.01)
    return dict(rows=scores,summary=summaries,tests=tests,
                accepted=all(t["accepted"] for t in tests.values()),seconds=time.monotonic()-start)


def test(out):
    exe=compile_cpp(out,True)
    # A single centered isotropic point, one pixel and six cameras. Its RGB
    # gradient and visibility, and therefore every moment, are analytic.
    pt=np.zeros((2,16),"<f4")
    pt[:,8:11]=.01
    pt[0,2]=1
    pt[0,4:8]=[.5,.25,.75,.5]
    pt[1,2]=-1
    poses=np.tile(np.r_[np.eye(3).ravel(),0,0,0,1,1,0,0],(6,1))
    frames=np.zeros((6,1,1,3),np.uint8)
    m,proof=stream(exe,pt,poses,frames,range(6),out/"test.bin",True)
    basis=np.array([1,0,0,-1])
    check(np.array_equal(m[0,:16],3*np.outer(basis,basis).ravel()) and
          np.array_equal(m[0,16:28],-1.5*np.outer(basis,pt[0,4:7]).ravel()) and
          m[0,29]==6 and not m[1].any(),"Analytic visibility or gradient mismatch")
    changed,r=split(pt,m,2,1)
    check(r["parents"]==[0] and r["pruned"]==[1] and changed[0,0]<0<changed[1,0],"Split")
    const,linear,k=sidecars(m)
    check(k==1 and not const[:,1:].any() and (linear[0,3]>0).all()
          and not linear[1].any() and (tint(pt,linear,poses[0,9:12])[0,4:7]<pt[0,4:7]).all(),"Sign")
    # Axis-balanced directions and a known linear residual.
    directions=np.c_[np.ones(6),np.vstack([np.eye(3),-np.eye(3)])]
    m[0,:16]=(directions.T@directions).ravel()
    m[0,16:28]=(directions.T@np.tile(.1*directions[:,1,None],(1,3))).ravel()
    const,linear,_=sidecars(m)
    check(not const.any() and np.allclose(linear[0,1],.18/3.01) and not linear[0,[0,2,3]].any(),"Linear fit")
    ablate.compile_checked(out)
    return dict(analytic=proof,split=r,raster_oracle=True)


def budget(out):
    check(shutil.disk_usage(out).free>=10<<30,"Disk guard")
    peak=max(resource.getrusage(mode).ru_maxrss for mode in (resource.RUSAGE_SELF,resource.RUSAGE_CHILDREN))
    check(peak<=13<<30,"CPU memory guard")
    return peak


def run(args):
    os.umask(0o077)
    start=time.monotonic()
    src=sources()
    stage,scene,out=args.stage,args.scene,args.out.resolve()
    out.mkdir(mode=0o700)
    budget(out)
    record=dict(stage=stage,scene=scene,sources=src,baseline=PIN,fit=FIT.tolist(),
                evaluation=HELD.tolist(),raw_reads=0,dev_reads=0,final_reads=0,
                scope="v0.6 saw all 255 training views, 51 reserved only from these updates")
    if stage=="test":
        record.update(test(out))
    else:
        check(scene in ("room","kitchen"),"Need scene")
        points,poses,frames,record["model"]=load(scene)
        record["size"]=list(frames.shape[1:3][::-1])
        record["training_reads"]=255
        if stage=="moments":
            exe=compile_cpp(out,True)
            m,record["stats"]=stream(exe,points,poses,frames,FIT,out/"moments.bin",True)
            record["occupied"]=int((m[:,29]>0).sum())
            record["eligible"]=int(((m[:,29]>=6)&(m[:,0]>=1)).sum())
        else:
            info=verified(args.input/"report.json",args.pin)
            check(info["status"]=="PASS" and info["stage"]=="moments" and all(info[k]==record[k] for k in
                 ("model","scene","sources","fit","evaluation","baseline","size")),"Invalid moments parent")
            path=args.input/"moments.bin"
            check(path.stat().st_size==N*240 and digest(path)==info["stats"]["sha256"],"Moments changed")
            m=np.fromfile(path,"<f8").reshape(N,30)
            check(np.isfinite(m).all() and (m[:,0]>=0).all(),"Invalid moments")
            record["parent"]=args.pin
            models={"base":(points,None)}
            if stage=="direction":
                const,linear,record["eligible"]=sidecars(m)
                for name,side in (("control",const),("candidate",linear)):
                    file=out/(name+".f32")
                    with file.open("xb") as f:
                        side.tofile(f)
                    record[name]=dict(file=file.name,sha256=digest(file))
                    models[name]=(points,side)
            else:
                altered,record["split"]=split(points,m)
                exe=compile_cpp(out,False)
                for name,model in (("control",points),("candidate",altered)):
                    result,record[name]=stream(exe,model,poses,frames,FIT,out/(name+".bin"),False)
                    models[name]=(result,None)
            record["scoring"]=score(ablate.compile_checked(out),poses,frames,models)
            print(record["scoring"]["summary"],record["scoring"]["tests"],flush=True)
    check("mlx.core" not in sys.modules and src==sources(),"Runtime or source drift")
    record.update(status="PASS",peak_rss=budget(out),seconds=time.monotonic()-start)
    fit.write(out/"report.json",record)
    print(scene,stage,record["seconds"],digest(out/"report.json"),flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--stage",required=True,choices=("test","moments","density","direction"))
    cli.add_argument("--scene",choices=("room","kitchen"))
    cli.add_argument("--input",type=Path)
    cli.add_argument("--pin")
    cli.add_argument("--out",required=True,type=Path)
    run(cli.parse_args())
