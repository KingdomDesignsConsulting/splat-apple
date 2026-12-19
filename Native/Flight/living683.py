"""CPU-only appearance refinement of the sealed original-view Living Room fit."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import resource
import signal
import subprocess
from time import monotonic

import ablate
import fit
import living659
import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

BASE = "cb893af5587f577577b38878c4f4fa85660b57279e49eef18a56a9732f56f207"
PREP = "af6dbee79b3580b3fb662d7d73b48f207c9f16922481e2b9639c82f0e42675a9"
PHOTOS = "dcaa16afbeea4939c51eb1a09712593fcf4e8ce617833a69ab7a1174934fe85f"
TRAIN = "c537f82351f32147487ed75ef923aac8d6f286bff56caa7dc4281ea6bb619d11"
LEARN = "2a7869f8fc164e5a066e6bca382f47571c0750f27b3b4dd3eca981d41f201dae"
EXACT = {
    "fit.py":"7a4280f54bbcf5ec0760a1a0c0fa757130516397cb5c2a2316a3f9a22e97c3f0",
    "living659.py":"db4958917e3287aa6fc623f4ec2cc0c933a2fce6dbd5f957f608df3c5f02e33d",
    "learn.cpp":"216474e8cc7cdb65a5ab364c92c3adeb5d05a1fe0ed9a61a6a7398779c0652e5",
    "learn683.cpp":"10cb896b8a6c474280f8f5976d0206852683807767a398168bd260209b2302eb",
    "ablate.py":"d128f303e829390fdd31105cd5cb2495f2ffa968659c6aabb7e76c13900eb38d",
    "cpu.cpp":"2732c053aed791f4685b090c8c9f26fc89656ea780c2d2361b5d5ebdef8f5326",
    "reference.py":"1f5634a869d40e98ce3f24dd0b146046a590f7d373e8e76401f0d4e5f9e7f019",
    "diagnose.py":"3b8796f7e11fe7ed1ca20b52757999ddfc22f5d885cc94dc97972b810a2a20ac",
}
ARMS = {
    685: ("rgb", (384,216)),
    686: ("full", (384,216)),
    687: ("full", (640,360)),
    688: ("robust", (640,360)),
}
DEV_SIZE = (640,360)
PHOTO = re.compile(r"LivingRoom_[0-9]{4}\.jpg")


def digest(path):
    with Path(path).open("rb") as file:
        h=sha256()
        while data:=file.read(1<<20):
            h.update(data)
        return h.hexdigest()


def verified(path, pin):
    fit.check(path.is_file() and not path.is_symlink() and digest(path)==pin,
              "Exact input changed: "+path.name)


def read(path, pin):
    verified(path,pin)
    return json.loads(path.read_bytes())


def partition(n):
    fit.check(n==248,"Unexpected original-view population")
    sample=[(2*i+1)*n//48 for i in range(24)]
    control=sample[2::3]
    dev=[i for i in sample if i not in control]
    remaining=[i for i in range(n) if i not in sample]
    fit_indices=[remaining[(2*i+1)*len(remaining)//192] for i in range(96)]
    fit.check(len(set(dev+control+fit_indices))==120,"Partition overlap")
    return dict(development=dev,confirmation=control,refine=fit_indices)


def load(args):
    base=read(args.base/"report.json",BASE)
    prep=read(args.prepared/"report.json",PREP)
    staged=read(args.prepared/"staged.json",prep["staged"])
    manifest=read(args.manifest,PHOTOS)
    fit.check(base["status"]=="PASS" and prep["status"]=="PASS" and not prep["test_reads"]
              and not base["flythrough_reads"] and base["photos"]==PHOTOS and base["points"]==147442
              and prep["frames"]==286 and staged["size"]==[3840,2160] and manifest["size"]==staged["size"],
              "Train-only baseline")
    images={r["name"]:r["sha256"] for r in staged["training_views"]}
    fit.check(images=={n:r["sha256"] for n,r in manifest["photos"].items()} and len(images)==286
              and all(PHOTO.fullmatch(n) for n in images),"Exact original photo provenance")
    cameras=read(args.base/"cameras.json",base["cameras"])
    verified(args.base/"living-room.bin",base["output"])
    model=np.fromfile(args.base/"living-room.bin","<f4").reshape(-1,16)
    poses=np.asarray(cameras["poses"],dtype="<f4")
    names=cameras["names"]
    fit.check(cameras["original_map"]==base["map"] and (cameras["width"],cameras["height"])==(384,216)
              and poses.shape==(248,16) and len(set(names))==248 and set(names)<=set(images),
              "Exact camera normalization")
    audit_model(model,model,False)
    return base, model, poses, names, images


def audit_model(rows, reference, rgb_only):
    fit.check(rows.shape==reference.shape==(147442,16) and np.isfinite(rows).all()
              and np.array_equal(rows[:,:4],reference[:,:4])
              and np.all((rows[:,4:8]>=0)&(rows[:,4:8]<=1)),"Model identity or finite appearance")
    cov=np.zeros((len(rows),3,3),dtype=float)
    cov[:,range(3),range(3)]=rows[:,8:11]
    cov[:,(0,0,1),(1,2,2)]=rows[:,12:15]
    cov[:,(1,2,2),(0,0,1)]=rows[:,12:15]
    fit.check(np.min(np.linalg.eigvalsh(cov))>0,"Non-positive covariance")
    if rgb_only:
        fit.check(np.array_equal(rows[:,7:],reference[:,7:]),"RGB-only modified geometry/alpha")
    return dict(rows=len(rows),fixed_positions=True,positive_covariance=True,
                changed_rgb=int(np.any(rows[:,4:7]!=reference[:,4:7],axis=1).sum()),
                changed_opacity=int((rows[:,7]!=reference[:,7]).sum()),
                changed_covariance=int(np.any(rows[:,8:15]!=reference[:,8:15],axis=1).sum()))


def image(args,name,pin,size):
    fit.check(PHOTO.fullmatch(name),"Unexpected non-training input")
    file=args.prepared/"images"/name
    verified(file,pin)
    with Image.open(file) as src:
        fit.check(src.size==(3840,2160),"Exact original training dimensions")
        return np.asarray(src.convert("RGB").resize(size,Image.Resampling.LANCZOS))


def scaled(pose,size):
    p=pose.astype(float)
    scale=np.asarray(size)/np.array([384,216])
    p[12:14]*=scale
    p[14:16]=(p[14:16]+.5)*scale-.5
    return p


def measure(args,engine,model,poses,names,images,indices,size):
    scores=[]
    for i in indices:
        name=names[i]
        t=image(args,name,images[name],size)
        p=scaled(poses[i],size)
        rgb,proof=ablate.raster(engine,model,*size,p[:9].reshape(3,3),p[9:12],p[12:16])
        m=ablate.ref.metrics(rgb,t)
        luma=lambda data: data.astype(float)@np.array([.2126,.7152,.0722])/255
        edge=lambda data: np.sqrt(np.mean(np.diff(data,axis=1)**2)+np.mean(np.diff(data,axis=0)**2))
        scores.append(dict(index=i,photo=images[name],mse=m["mse"],ssim=m["ssim"],
                           coverage_half=proof["coverage_half"],coverage=proof["coverage"],
                           clip_scale=proof["clip_scale"],target_edge=edge(luma(t)),
                           render_edge=edge(luma(rgb))))
    mean=lambda k: float(np.mean([r[k] for r in scores]))
    return dict(size=list(size),views=len(scores),psnr=float(-10*np.log10(max(mean("mse"),1e-10))),
                ssim=mean("ssim"),coverage_half=mean("coverage_half"),
                edge_target=mean("target_edge"),edge_render=mean("render_edge"),rows=scores)


def replay(args,base,model):
    program=args.base/"learn"
    packet=args.base/"train.dat"
    verified(program,LEARN)
    verified(packet,TRAIN)
    dest=args.out/"replay.bin"
    with packet.open("rb") as stream, dest.open("xb") as output:
        subprocess.run([program],stdin=stream,stdout=output,timeout=100,check=True)
    verified(dest,base["output"])
    return dict(exact_replay=True,output=digest(dest),packet=TRAIN,learner=LEARN)


def learn(args,model,poses,names,images,indices):
    method,size=ARMS[args.phase]
    source=Path(__file__).with_name("learn683.cpp")
    exe=args.out/"learner"
    subprocess.run(["/usr/bin/clang++","-std=c++17","-O3","-ffp-contract=off",str(source),
                    "-o",str(exe)],check=True,timeout=30)
    packet=args.out/"train.dat"
    order=np.random.default_rng(20402).permutation(indices)
    with packet.open("xb") as f:
        np.array([len(model),*size,len(order),5],"<i4").tofile(f)
        model.tofile(f)
        for i in order:
            scaled(poses[i],size).astype("<f4").tofile(f)
            name=names[i]
            (image(args,name,images[name],size).astype("<f4")/np.float32(255)).tofile(f)
    dest=args.out/"living-room.bin"
    with packet.open("rb") as stream,dest.open("xb") as output:
        subprocess.run([exe,method],stdin=stream,stdout=output,timeout=105,check=True)
    rows=np.fromfile(dest,"<f4").reshape(-1,16)
    audit=audit_model(rows,model,method=="rgb")
    return rows,dict(arm=method,fit_size=list(size),train_views=len(order),
                     train_indices=[int(i) for i in order],model=digest(dest),audit=audit)


def prior(value,phase,part):
    folder,pin=value.rsplit(",",1)
    path=Path(folder)
    data=read(path/"report.json",pin)
    fit.check(data["status"]=="PASS" and data["phase"]==phase and data["base"]==BASE
              and data["partition"]==part and data["source"]==digest(Path(__file__)),
              "Exact preceding train-only evidence")
    return path,data


def export(args,base,model,part):
    fit.check(len(args.prior)==5,"Need baseline and four fixed arms")
    _,b=prior(args.prior[0],683,part)
    threshold=b["dev640"]
    candidates=[]
    summary=[]
    for phase,val in zip(ARMS,args.prior[1:],strict=True):
        path,r=prior(val,phase,part)
        score=r["dev640"]
        fit.check([x["photo"] for x in score["rows"]]==[x["photo"] for x in threshold["rows"]],"Score population differs")
        passed=(score["psnr"]>=threshold["psnr"]+.05 and score["ssim"]>=threshold["ssim"]-.005
                and score["coverage_half"]>=threshold["coverage_half"]-.01)
        summary.append(dict(phase=phase,psnr=score["psnr"],ssim=score["ssim"],
                            coverage_half=score["coverage_half"],eligible=passed))
        if passed:
            candidates.append((score["psnr"],-phase,path,r))
    chosen=665
    rows=model
    if candidates:
        _,negative,path,r=max(candidates,key=lambda x:(x[0],x[1]))
        chosen=-negative
        verified(path/"living-room.bin",r["model"])
        rows=np.fromfile(path/"living-room.bin","<f4").reshape(-1,16)
    audit_model(rows,model,False)
    dest=args.out/"living-room.bin"
    living659.write_binary(dest,rows)
    ply=args.out/"living-room.ply"
    living659.export_ply(ply,rows)
    with ply.open("rb") as stream:
        header=[]
        while True:
            line=stream.readline()
            fit.check(bool(line) and len(header)<40,"PLY header")
            header.append(line)
            if line==b"end_header\n":
                break
        fields=np.fromfile(stream,"<f4").reshape(-1,17)
    fit.check(fields.shape==(len(rows),17) and np.array_equal(fields[:,:3],rows[:,:3])
              and np.allclose(fields[:,6:9]*.28209479177387814+.5,rows[:,4:7],atol=2e-7,rtol=0),
              "PLY geometry/color roundtrip")
    fit.check(np.allclose(1/(1+np.exp(-fields[:,9])),rows[:,7],rtol=0,atol=1.1e-5),
              "PLY opacity roundtrip")
    axes=Rotation.from_quat(fields[:,[14,15,16,13]].astype(float)).as_matrix()
    cov=(axes*np.exp(2*fields[:,None,10:13].astype(float)))@np.swapaxes(axes,1,2)
    fit.check(np.allclose(np.diagonal(cov,axis1=1,axis2=2),rows[:,8:11],rtol=1e-5,atol=1e-10)
              and np.allclose(cov[:,(0,0,1),(1,2,2)],rows[:,12:15],rtol=2e-5,atol=2e-9),
              "PLY covariance roundtrip")
    return dict(chosen=chosen,arms=summary,baseline_psnr=threshold["psnr"],
                model=digest(dest),ply=digest(ply),roundtrip=True)


def main(args):
    start=monotonic()
    os.umask(0o077)
    signal.alarm(180)
    for name,pin in EXACT.items():
        verified(Path(__file__).with_name(name),pin)
    base,model,poses,names,images=load(args)
    part=partition(len(names))
    args.out.mkdir(mode=0o700)
    result=dict(status="PASS",phase=args.phase,source=digest(Path(__file__)),base=BASE,
                scope="Original train photos only; P665 already trained on all; no heldout claim",
                partition=part,gpu=False,flythrough_reads=0)
    if args.phase==683:
        engine=ablate.compile_checked(args.out)
        result["dev384"]=measure(args,engine,model,poses,names,images,part["development"],(384,216))
        result["dev640"]=measure(args,engine,model,poses,names,images,part["development"],DEV_SIZE)
        result["confirmation_reads"]=0
    elif args.phase==684:
        result.update(replay(args,base,model),confirmation_reads=0)
    elif args.phase in ARMS:
        rows,info=learn(args,model,poses,names,images,part["refine"])
        result.update(info)
        result["dev640"]=measure(args,ablate.compile_checked(args.out),rows,poses,names,images,
                                 part["development"],DEV_SIZE)
        result["confirmation_reads"]=0
    elif args.phase==689:
        result.update(export(args,base,model,part),confirmation_reads=0)
    else:
        fit.check(len(args.prior)==1,"Exact selected export")
        path,r=prior(args.prior[0],689,part)
        verified(path/"living-room.bin",r["model"])
        verified(path/"living-room.ply",r["ply"])
        rows=np.fromfile(path/"living-room.bin","<f4").reshape(-1,16)
        result.update(chosen=r["chosen"],candidate=r["model"],confirmation_reads=len(part["confirmation"]))
        audit_model(rows,model,False)
        engine=ablate.compile_checked(args.out)
        old=measure(args,engine,model,poses,names,images,part["confirmation"],DEV_SIZE)
        new=measure(args,engine,rows,poses,names,images,part["confirmation"],DEV_SIZE)
        result.update(baseline=old,candidate_scores=new,
                      promotion_gate=r["chosen"]!=665 and new["psnr"]>=old["psnr"]+.05
                      and new["ssim"]>=old["ssim"]-.005 and new["coverage_half"]>=old["coverage_half"]-.01)
    result.update(elapsed=monotonic()-start,peak_rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    fit.write(args.out/"report.json",result)
    print(args.phase,result["status"],digest(args.out/"report.json"),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase",type=int,choices=range(683,691))
    for name in ("base","prepared","manifest","out"):
        parser.add_argument("--"+name,type=Path,required=True)
    parser.add_argument("--prior",action="append",default=[])
    main(parser.parse_args())
