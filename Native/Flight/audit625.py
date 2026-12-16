"""Training-only foreground, tail and resolution transfer diagnostic, Phases 625–632.
Use --out NEW --plan-only first. After review use --out NEW --plan FILE --sha SHA256.
Single CPU worker. No model updates, new camera access or release qualification.
"""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import resource
import signal
import subprocess
from time import monotonic
import numpy as np
from PIL import Image
from scipy.ndimage import label

import color617 as c
import scaling as hd
from color617 import t,p,m,s,fit,check,budget,digest,pin

PREV=fit.DATA/"phase617-color-20261216-002337"
REPORT="bb2e6a2f01a8f249aa11ab663f60148b1b5870f5c5213c572363a3961283565f"
RIM=fit.DATA/"phase611-rim-20261215-024624"
RIM_PIN="560a7b6b06ef53124300f48bc7442c022ff50d05c0623b18b4765f1d28e2030a"
SIGNED=fit.DATA/"phase612-clipped-20261215-051936"
RECEIPTS={
 "room":("room-1920-native-20261215-052118","d32a06a2e94f3aae1c10155240f6cf05a3e565ac5fcc8cf11c1c71002f217fc9"),
 "kitchen":("kitchen-1920-native-20261215-052131","527c83eb00018922035520eb09177acf6caac9c24157fee806fd30ec9c3a2a54")}
PINS={**p.SOURCES,**t.PINS,"trace615.py":c.OBSERVER,"progressive.py":s.PROG,
      "sweep613.py":m.SWEEP,"color617.py":"a81cd9266e11c3a7e217a97277589d3cae24c2df3d7135285610b4afe81c5fd3",
      "scaling.py":"72ef7f853c4c2e1310474a528af341489bf9fa66aa72a1d50f62e38ea4fd4a8f"}
SIZE=(1024,576)
Y,X=np.ogrid[:576,:1024]
BORDER=(Y<64)|(Y>=512)|(X<64)|(X>=960)
LUMA=np.array([.2126,.7152,.0722])


def safe(out):
    budget(out)
    check(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss<3<<30,"Diagnostic RSS")
    check(sum(f.stat().st_size for f in out.iterdir())<96<<20,"Diagnostic disk")


def split(poses,prior):
    held=set(range(2,255,5))
    past=set(prior["excluded"]+prior["test"])
    check(len(past)==16 and past<=held and len(set(prior["train"]))==16 and
          not held.intersection(prior["train"]),"Previous split")
    other=c.spread(poses,held-past,12)
    pool=sorted(held-past-set(other))
    check(len(pool)==23,"Remaining pool")
    # Stratify by distance to nearest P617 update camera. Partition is pose-only.
    xyz=poses[:,9:12]-np.median(poses[:,9:12],axis=0)
    radius=np.sqrt(np.mean(np.sum(xyz**2,axis=1)))
    f=poses[:,6:9]
    vectors=np.column_stack((xyz/radius,f/np.linalg.norm(f,axis=1)[:,None]))
    dist=np.linalg.norm(vectors[:,None]-vectors[prior["train"]],axis=2).min(1)
    check(np.isfinite(dist).all(),"Embedding")
    groups=np.array_split(sorted(pool,key=lambda j:(dist[j],j)),3)
    selected=[g[np.linspace(0,len(g)-1,4).round().astype(int)].tolist() for g in groups]
    ids=sum(selected,[])
    check(len(set(ids))==12 and set(ids)<=set(pool),"Score disjointness")
    return dict(groups=selected,distances=dist[ids].tolist(),excluded=sorted(past),exclude619=other)


def calibration(doc,poses,height,ids):
    table=np.array(doc["poses"])[ids]
    check(np.array_equal(table[:,:12],poses[ids,:12]),"Extrinsics")
    center=lambda w,h: np.array([0,0,(w-1)/2,(h-1)/2],np.float32)
    lens=table[:,12:].astype(np.float32)
    runtime=(lens-center(doc["width"],doc["height"]))/np.float32(doc["width"])*np.float32(1920)+center(1920,1080)
    # Invert the resize at pixel centers.
    rt=(runtime.astype(float)+[0,0,.5,.5])*(1024/1920)-[0,0,.5,.5]
    target=poses[ids,12:]-[0,0,0,(height-576)/2]
    corners=np.array([[x,y] for x in [0,1023] for y in [0,575]])
    rays=(corners-target[:,None,2:])/target[:,None,:2]
    drift=rays*rt[:,None,:2]+rt[:,None,2:]-corners
    check(np.max(abs(drift))<.25,"Corner calibration")
    return dict(crop_y=(height-576)/2,lens_delta=(rt-target).mean(0).tolist(),
                maximum_corner_px=float(np.max(abs(drift))))


def plan():
    for name,pinval in PINS.items():
        pin(p.ROOT/name,pinval)
    pin(p.PACK/"report.json",p.PACK_SHA)
    rc=m.read(m.RC/"report.json",m.RC_PIN)
    prev=m.read(PREV/"report.json",REPORT)
    past=m.read(PREV/"cameras.json",prev["cameras"])
    pin(RIM/"report.json",RIM_PIN)
    trace=m.read(c.BASE/"report.json",c.TRACE)
    pin(c.BASE/"cpu",trace["old"])
    pin(SIGNED/"src/Scene.swift","e63b2984c7d9ee5007b5dbbe8f38d22e83adee24447fe1060d4a8e4cd1bdb1b4")
    result={}
    for info in rc["scenes"]:
        scene=info["scene"]
        for directory in (m.RC,SIGNED/"Build/Library"):
            pin(directory/(scene+".bin"),info["binary"])
            doc=m.read(directory/(scene+".json"),info["cameras"])
        poses,_,level=p.inputs(scene,1024)
        check(level["poses"]==past[scene]["poses"],"Pose identity")
        row=split(poses,past[scene])
        row["calibration"]=calibration(doc,poses,level["size"][1],sum(row["groups"],[])+s.ANCHORS[scene])
        row.update(binary=info["binary"],poses=level["poses"],runtime=RECEIPTS[scene][1])
        result[scene]=row
    check(set(result)==set(RECEIPTS),"Scenes")
    return dict(script=digest(Path(__file__)),pins=PINS,previous=REPORT,parent=m.RC_PIN,pack=p.PACK_SHA,
                trace=c.TRACE,rim=RIM_PIN,scenes=result)


def build(out):
    src=(p.ROOT/"trace615.cpp").read_text()
    before="w>1280||h<1||h>720"
    check(src.count(before)==1,"Raster shape")
    path=out/"hd.cpp"
    with path.open("x") as f:
        f.write(src.replace(before,"w>1920||h<1||h>1080"))
    exe=out/"observer"
    subprocess.run(["/usr/bin/clang++","-std=c++17","-O3","-ffp-contract=off",path,"-o",exe],
                   timeout=45,check=True)
    t.smoke(exe)
    return exe


def resize(image):
    return np.asarray(Image.fromarray(image).resize(SIZE,Image.Resampling.LANCZOS))


def render(exe,packet,limit,width):
    h=width*9//16
    check(len(packet)>0 and packet.shape[1]==13,"Packet")
    rgb,tr,_=t.trace(exe,packet,limit,width,h)
    check(np.isfinite(tr).all(),"Trace")
    # Average continuous mass over normalized target pixel footprints, no Lanczos ringing.
    maps=[]
    for x in (tr[:,:,1]+tr[:,:,2],tr[:,:,3],tr[:,:,0],tr[:,:,5]):
        arr=x.astype(np.float32)
        if width!=1024:
            # Exact pixel overlap for ratio 15/8. Apply separable box integration.
            z=np.arange(8)[:,None]*15
            j=np.arange(15)[None,:]*8
            kernel=np.maximum(0,np.minimum(z+15,j+8)-np.maximum(z,j)).astype(np.float32)/15
            arr=(arr.reshape(-1,15)@kernel.T).reshape(h,1024)
            arr=(arr.T.reshape(-1,15)@kernel.T).reshape(1024,576).T
        maps.append(arr)
    check(np.max(abs(sum(maps[:3])-1))<1e-5,"Resampled mass")
    return rgb.copy(),maps
def measure(rgb,target,maps):
    local,shell,trans,box=maps
    residual=(rgb-target)/255
    energy=(residual**2).mean(2)
    target_y=target@LUMA
    bias=residual@LUMA
    grad=np.hypot(*np.gradient(target_y))
    fg=local>=.8
    bg=shell>=.5
    total=energy.sum()
    check(total>0 and not np.any(fg&bg),"Class overlap")
    masks=dict(foreground=fg,shell=bg,mixed=~(fg|bg),foreground_edge=fg&(grad>=8),
               border=BORDER,undercovered=trans>.05,boundary=box>=.05,dark=bias<-.08)
    rows={}
    for name,mask in masks.items():
        n=int(mask.sum())
        amount=float(energy[mask].sum())
        rows[name]=dict(pixels=n,share=amount/total,mse=amount/n if n else None)
    tiles=energy.reshape(18,32,32,32).mean((1,3)).ravel()
    top=np.argsort(-tiles,kind="stable")[:58]
    labels,count=label(energy>.01)
    area=int(np.bincount(labels.ravel())[1:].max(initial=0))
    return dict(rgb=sha256(rgb).hexdigest(),psnr=float(-10*np.log10(energy.mean())),
                mae=float(abs(residual).mean()),mean_signed=float(bias.mean()),classes=rows,
                low_coverage=float(trans.mean()),largest_component=area,components=int(count),
                p90_tile=float(np.quantile(tiles,.9)),worst58=float(tiles[top].sum()/tiles.sum()),
                top=top.tolist(),maps=[sha256(v.tobytes()).hexdigest() for v in maps])


def hd_inputs(model,pos):
    cam=pos.copy()
    cam[12:14]*=1920/1024
    cam[14:]=(cam[14:]+.5)*(1920/1024)-.5
    uv,cov,rgba=hd.projected(model,cam)
    view=(model[:,:3]-cam[9:12])@cam[:9].reshape(3,3).T
    ids=np.flatnonzero((view[:,2]>.01)&(model[:,7]>=1/255))
    ids=ids[np.argsort(-view[ids,2],kind="stable")]
    check(np.array_equal(model[ids,4:8],rgba),"Stable depth")
    return uv,cov,np.column_stack((rgba,ids,np.zeros(len(ids))))


def case(scene,i,grid,model,limit,exe,anchor=None):
    pos,frame=p.target(grid,i)
    pos=pos.copy()
    y=(len(frame)-576)/2
    pos[15]-=y
    k=int(y)
    target=(1-y+k)*frame[k:k+576].astype(float)+(y-k)*frame[k+1:k+577]
    projection=hd_inputs(model,pos)
    row=dict(camera=i,target=grid[2]["frames"][i])
    packet,area,scale=hd.allocate("clipped",*projection)
    check(area<=48000000,"HD cap")
    raw,maps=render(exe,packet,limit,1920)
    image=resize(raw)
    row.update(area=area,scale=scale,clipped=measure(image,target,maps))
    if anchor:
        proof,=[x for x in anchor if (x["scene"],x["view"],x["arm"])==(scene,i,"clipped")]
        file=RIM/f"{scene}-{i}-clipped.png"
        pin(file,proof["png"])
        with Image.open(file) as old:
            check(np.array_equal(raw,np.asarray(old)),"P611 replay")
        name,receipt=RECEIPTS[scene]
        directory=SIGNED/name
        job=m.read(directory/"receipt.json",receipt)
        check(job["status"]=="PASS" and job["lock_events"][-1]["event"]=="owner_closed","P612 closure")
        f=directory/"frames"/f"{i}.bgra"
        pin(f,job["outputs"]["hashes"][f.name])
        pix=np.fromfile(f,"u1").reshape(1080,1920,4)
        check(np.all(pix[:,:,3]==255),"Opaque")
        observed=resize(pix[:,:,2::-1])
        base=measure(observed,target,maps)
        corr=float(np.corrcoef((observed-target).ravel(),(image-target).ravel())[0,1])
        delta=float(np.abs(observed.astype(float)-image).mean())
        check(corr>=.995 and delta<1,"CPU proxy")
        row.update(native_rgb=base["rgb"],native_psnr=base["psnr"],correlation=corr,mae_codes=delta)
        return row
    packet,area,scale=hd.allocate("uniform",*projection)
    check(area<=48000000,"Uniform bound")
    uniform,umaps=render(exe,packet,limit,1920)
    row.update(uniform_area=area,uniform_scale=scale,uniform=measure(resize(uniform),target,umaps))
    args=(1024,576,pos[:9].reshape(3,3),pos[9:12],pos[12:])
    packet,ids=t.project(model,*args)
    rgb,maps=render(exe,np.column_stack((packet,ids,np.zeros(len(ids)))),limit,1024)
    expected,proof=p.ablate.raster(c.BASE/"cpu",model,*args)
    check(np.array_equal(rgb,expected),"Parent replay")
    row.update(parent=measure(rgb,target,maps),parent_scale=proof["clip_scale"])
    row["retained"]=len(set(row["parent"]["top"])&set(row["clipped"]["top"]))
    row["allocation_gain"]=row["clipped"]["psnr"]-row["uniform"]["psnr"]
    row["resolution_gain"]=row["uniform"]["psnr"]-row["parent"]["psnr"]
    return row


def summary(rows):
    check(len(rows)==12,"Partial panel")
    def recurrence(v):
        counts=np.asarray(v).astype(int).reshape(3,4).sum(1)
        return dict(by_stratum=counts.tolist(),recurs=bool(counts.sum()>=9 and counts.min()>=2))
    out={key:recurrence([r[key]>0 for r in rows]) for key in ("allocation_gain","resolution_gain")}
    out["tail_half"]=recurrence([r["retained"]>=29 for r in rows])
    for key in ("parent","uniform","clipped"):
        cases=[r[key] for r in rows]
        rank={}
        for name in cases[0]["classes"]:
            groups=[x["classes"][name] for x in cases]
            ratio=[g["share"]-g["pixels"]/(1024*576) for g in groups]
            rank[name]=dict(mean_excess=float(np.mean(ratio)),mean_share=float(np.mean([g["share"] for g in groups])),
                            **recurrence(np.array(ratio)>0))
        out[key]=dict(classes=rank,median_psnr=float(np.median([x["psnr"] for x in cases])),
                      mean_worst58=float(np.mean([x["worst58"] for x in cases])))
    return out


def main(args):
    os.umask(0o077)
    signal.alarm(300)
    start=monotonic()
    out=args.out
    out.mkdir(mode=0o700)
    safe(out)
    check(all(os.getenv(n)=="1" for n in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","VECLIB_MAXIMUM_THREADS")),"Threads")
    current=plan()
    if args.plan_only:
        fit.write(out/"plan.json",current)
        return
    check(args.sha and current==m.read(args.plan,args.sha),"Plan mismatch")
    exe=build(out)
    archive=m.read(RIM/"report.json",RIM_PIN)["records"]
    dense_name,dense_pin=p.ablate.SERIES["dense"]
    dense=m.read(fit.DATA/dense_name/"report.json",dense_pin)
    reports={}
    for scene,details in current["scenes"].items():
        limit,=[x["sparse"] for x in dense["scenes"] if x["scene"]==scene]
        model=np.fromfile(m.RC/f"{scene}.bin","<f4").reshape(350000,16)
        p.validate(model)
        grid=p.inputs(scene,1024)
        rows=[]
        controls=[]
        for i in s.ANCHORS[scene]+sum(details["groups"],[]):
            anchor=i in s.ANCHORS[scene]
            row=case(scene,i,grid,model,limit,exe,archive if anchor else None)
            (controls if anchor else rows).append(row)
            safe(out)
            print(scene,len(controls),len(rows),flush=True)
        reports[scene]=dict(controls=controls,rows=rows,summary=summary(rows))
        fit.write(out/(scene+".json"),reports[scene])
    check(plan()==current,"Inputs changed")
    safe(out)
    fit.write(out/"report.json",dict(status="PASS",scope="Training diagnostics only. Shared previous training.",
              plan=args.sha,exe=digest(exe),scenes=reports,prepared_reads=28,raw_reads=0,dev_reads=0,final_reads=0,
              elapsed=monotonic()-start,peak_rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out",required=True,type=Path)
    group=cli.add_mutually_exclusive_group(required=True)
    group.add_argument("--plan-only",action="store_true")
    group.add_argument("--plan",type=Path)
    cli.add_argument("--sha")
    main(cli.parse_args())

