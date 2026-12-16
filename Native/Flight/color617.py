"""P617. Bounded CPU shell RGB pilot. Training diagnostics only."""
import argparse
import json
import signal
from pathlib import Path
from hashlib import sha256
import os
import resource
from time import monotonic
import trace615 as t
from trace615 import p, m, s, fit, pin, digest, check, budget, np, Image

BASE=fit.DATA/"phase615-trace-20261216-001915"
TRACE="bf5218d8045b6a07a5e7acd85c786732c0c682c082308f1aa71b5d4474f0d821"
EARLIER="5e5985a1ec1da95b5c605a9556544545d74634de1d6511ccf04c5de8ed1c7413"
OBSERVER="1938d2af1fff9b5c2312b1a010c367d859d7f5590d0b6fc7bdbf601eef32c98d"
SHELL=330000


def frame(scene,i):
    grid=p.inputs(scene,1024)
    pos,photo=p.target(grid,i)
    pos=pos.copy()
    top=(len(photo)-576)/2
    pos[15]-=top
    j=int(top)
    target=(1-top+j)*photo[j:j+576].astype(float)+(top-j)*photo[j+1:j+577]
    return (1024,576,pos[:9].reshape(3,3),pos[9:12],pos[12:]),target,grid[2]["frames"][i]


def spread(poses,pool,n):
    ids=np.array(sorted(pool))
    centers=poses[ids,9:12]
    centers=centers-np.median(centers,axis=0)
    radius=np.sqrt(np.mean(np.sum(centers**2,axis=1)))
    forward=poses[ids,6:9]
    vectors=np.column_stack((centers/radius,forward/np.linalg.norm(forward,axis=1)[:,None]))
    check(np.isfinite(vectors).all(),"Pose embedding")
    distance=lambda x: np.sum((vectors-x)**2,axis=1)
    selected=[int(np.argmax(distance(vectors.mean(0))))]
    nearest=distance(vectors[selected[0]])
    for _ in range(n-1):
        nearest[selected]=-1
        k=int(np.argmax(nearest))
        selected.append(k)
        nearest=np.minimum(nearest,distance(vectors[k]))
    return ids[selected].tolist()


def plan(scene,prior):
    level=json.loads((p.PACK/"report.json").read_bytes())["scenes"][scene]["levels"]["1024"]
    path=p.PACK/f"{scene}-1024.npy"
    pin(path,level["poses"])
    poses=np.load(path,allow_pickle=False)
    check(poses.shape==(255,16) and np.isfinite(poses).all(),"Pose shape")
    past={v["camera"] for r in prior["results"] if r["scene"]==scene for v in r["views"]}
    sweep=m.read(m.PILOT/"report.json",m.REPORT)
    seen={i for r in sweep["results"] if r["scene"]==scene for i in r["score_views"]}
    check(seen==past,"Sweep split changed")
    check(len(past)==4 and past<=s.HELD,"Past views")
    train=spread(poses,s.TRAIN,16)
    test=spread(poses,s.HELD-past,12)
    check(len(set(train+test))==28 and not past.intersection(train+test),"Camera split")
    return dict(train=train,test=test,excluded=sorted(past),poses=level["poses"])


def support(scene,i,a,proof):
    check(i in s.TRAIN,"Fit leakage")
    args,target,identity=frame(scene,i)
    packet,index=t.project(a,*args)
    rgb,values,_=t.trace(BASE/"trace",np.column_stack((packet,index,np.zeros(len(index)))),1,1024,576)
    original,summary=p.ablate.raster(BASE/"cpu",a,*args)
    check(np.array_equal(rgb,original),"Fit replay")
    ids=values[:,:,7].astype(int)
    weights=values[:,:,6]
    proof.append(dict(camera=i,target=identity,rgb=sha256(rgb).hexdigest(),**summary))
    y,x=np.where((ids>=SHELL)&(weights>=.15))
    index=ids[y,x]-SHELL
    w=weights[y,x]
    e=np.clip(target[y,x]-rgb[y,x],-24,24)
    stats=np.zeros((20000,2,6))
    np.add.at(stats,(index,(y+x)%2),np.column_stack((np.ones(len(y)),w,w*w,w[:,None]*e)))
    return stats


def bounded(a,b):
    check(a.shape==b.shape==(350000,16) and a.dtype==b.dtype==np.dtype("<f4"),"Layout")
    check(a[:SHELL].tobytes()==b[:SHELL].tobytes() and
          a[SHELL:,:4].tobytes()==b[SHELL:,:4].tobytes() and
          a[SHELL:,7:].tobytes()==b[SHELL:,7:].tobytes(),"Forbidden bytes")
    p.validate(b)
    delta=(b[:,4:7].astype(float)-a[:,4:7])*255
    rows=np.flatnonzero(np.any(delta!=0,axis=1))
    check(len(rows)<=512 and np.abs(delta).max()<=8,"Unbounded")
    return rows,delta[rows]


def stage(scene,entry,cases,out):
    file=m.RC/(scene+".bin")
    pin(file,entry["binary"])
    a=np.fromfile(file,"<f4").reshape(350000,16)
    p.validate(a)
    b=a.copy()
    proof=[]
    stats=np.stack([support(scene,i,a,proof) for i in cases],axis=1)
    eligible=(stats[:,:,:,0]>=4).all(2)
    proposals=[]
    for index in np.flatnonzero(eligible.sum(1)>=2):
        obs=stats[index,eligible[index]].reshape(-1,6)
        num=obs[:,3:]
        consistent=(num>0).all(0)|(num<0).all(0)
        d=np.where(consistent,num.sum(0)/(obs[:,2]+.04*obs[:,0]).sum(),0)
        delta=np.clip(d,-8,8)
        if np.any(delta):
            proposals.append((float(obs[:,1].sum()),int(index),delta))
    for mass,index,d in sorted(proposals,key=lambda x:(-int(eligible[x[1]].sum()),-x[0],x[1]))[:512]:
        j=SHELL+index
        # Round toward the parent if casting to float32 would exceed the cap.
        rgb=a[j,4:7].astype(float)
        val=np.clip(rgb+d/255,0,1).astype("<f4")
        b[j,4:7]=np.where(np.abs(val-rgb)*255>8,np.nextafter(val,a[j,4:7]),val)
    rows,delta=bounded(a,b)
    dest=out/(scene+".bin")
    with dest.open("xb") as f:
        b.tofile(f)
    return dict(parent=entry["binary"],candidate=digest(dest),anchors=cases,proof=proof,
                eligible=eligible.sum(0).tolist(),overlap=int((eligible.sum(1)>=2).sum()),
                consistent=len(proposals),selected=len(rows),counts=eligible[rows-SHELL].sum(1).tolist(),
                rows=rows.tolist(),support=stats[rows-SHELL].tolist(),delta=delta.tolist())


def evaluate(scene,views,stage,out):
    a,b=[np.fromfile(d/(scene+".bin"),"<f4").reshape(350000,16) for d in (m.RC,out)]
    rows,deltas=bounded(a,b)
    check(rows.tolist()==stage["rows"] and deltas.tolist()==stage["delta"],"Move drift")
    records=[]
    for i in views:
        check(i in s.HELD,"Score leakage")
        args,target,identity=frame(scene,i)
        packet,ids=t.project(a,*args)
        original,attr,_=t.trace(BASE/"trace",np.column_stack((packet,ids,np.zeros(len(ids)))),
                                1,1024,576)
        # Sparse/interior split is unused. Shell cutoff is fixed at 330000.
        mask=attr[:,:,3]>=.50
        count=int(mask.sum())
        scores=[]
        for name,model in (("parent",a),("color",b)):
            rgb,proof=p.ablate.raster(BASE/"cpu",model,*args)
            if name=="parent":
                check(np.array_equal(rgb,original),"Parent observer")
            metrics=t.ref.metrics(rgb,target)
            path=out/f"{scene}-{i}-{name}.png"
            with path.open("xb") as f:
                Image.fromarray(rgb).save(f,format="PNG",compress_level=1)
            scores.append(dict(arm=name,psnr=metrics["psnr"],ssim=metrics["ssim"],mse=metrics["mse"],
                        local_abs=float(np.abs(rgb[mask]-target[mask]).sum()/255),png=digest(path),**proof))
        check(all(scores[0][k]==scores[1][k] for k in proof),"Coverage drift")
        diff=np.abs(rgb.astype(int)-original)
        records.append(dict(camera=i,target=identity,mask=sha256(mask).hexdigest(),mask_pixels=count,
                            changed=int(np.any(diff,axis=2).sum()),maximum=int(diff.max()),scores=scores))
        budget(out)
    mse,ssim,local=[np.array([[a[k] for a in v["scores"]] for v in records])
                     for k in ("mse","ssim","local_abs")]
    psnr=-10*np.log10(mse.mean(0))
    ss=ssim.mean(0)
    wins=int((mse[:,1]<mse[:,0]).sum())
    local=local.sum(0)/(3*max(1,sum(v["mask_pixels"] for v in records)))
    gates=dict(sufficient=bool(len(rows)),mask=min(v["mask_pixels"] for v in records)>=128,global_psnr=bool(psnr[1]>=psnr[0]+.04),
               global_ssim=bool(ss[1]>=ss[0]),wins=wins>=8,local_mae=bool(local[1]<=.97*local[0]))
    return dict(scene=scene,views=records,psnr=psnr.tolist(),ssim=ss.tolist(),local=local.tolist(),
                wins=wins,gates=gates,accepted=all(gates.values()))


def main(out):
    signal.alarm(180)
    start=monotonic()
    os.umask(0o077)
    out.mkdir(mode=0o700)
    budget(out)
    for name,value in {**p.SOURCES,**t.PINS,"trace615.py":OBSERVER,"progressive.py":s.PROG,
                       "sweep613.py":m.SWEEP}.items():
        pin(p.ROOT/name,value)
    control=m.read(BASE/"report.json",TRACE)
    prior=m.read(t.HISTORY/"report.json",EARLIER)
    pin(BASE/"cpu",control["old"])
    pin(BASE/"trace",control["exe"])
    rc=m.read(m.RC/"report.json",m.RC_PIN)
    pin(p.PACK/"report.json",p.PACK_SHA)
    plans={scene:plan(scene,prior) for scene in s.ANCHORS}
    plan_path=out/"cameras.json"
    fit.write(plan_path,plans)
    plan_pin=digest(plan_path)
    print("cameras",plan_pin,flush=True)
    stages={}
    for scene in s.ANCHORS:
        entry,=[e for e in rc["scenes"] if e["scene"]==scene]
        stages[scene]=stage(scene,entry,plans[scene]["train"],out)
        print(scene,"fit",stages[scene]["selected"],flush=True)
        budget(out)
    path=out/"fit.json"
    fit.write(path,stages)
    seal=digest(path)
    fit.write(out/"seal.json",dict(sha256=seal,cameras=plan_pin))
    print("sealed",seal,[(k,v["selected"],v["overlap"]) for k,v in stages.items()],flush=True)
    results=[]
    for scene,entry in stages.items():
        pin(m.RC/(scene+".bin"),entry["parent"])
        pin(out/(scene+".bin"),entry["candidate"])
        pin(plan_path,plan_pin)
        views=plans[scene]["test"]
        r=evaluate(scene,views,entry,out)
        results.append(r)
        print(scene,r["gates"],r["psnr"],r["ssim"],r["local"],r["wins"],flush=True)
    pin(path,seal)
    check(monotonic()-start<180 and sum(f.stat().st_size for f in out.iterdir())<128<<20,"Resource")
    fit.write(out/"report.json",dict(status="PASS",script=digest(Path(__file__)),rc=m.RC_PIN,
              pack=p.PACK_SHA,trace=TRACE,prior=EARLIER,seal=seal,results=results,
              disposition="CONTINUE" if all(r["accepted"] for r in results) else "REJECT",
              cameras=plan_pin,prepared_reads=56,raw_reads=0,dev_reads=0,final_reads=0,elapsed=monotonic()-start,
              rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
              scope="16 fit and 12 reserved per scene. Scores disjoint from P614/P616 within training only. RC1 saw all training views."))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out",type=Path,required=True)
    main(cli.parse_args().out)

