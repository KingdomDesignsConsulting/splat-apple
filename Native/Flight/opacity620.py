"""P619–624. Track-supported foreground opacity diagnostic. CPU only."""
import argparse
import json
import os
from pathlib import Path
import resource
import signal
import subprocess
from time import monotonic
import coverage618 as h
from coverage618 import c,np,t,m,s,p,fit,pin,digest,check,budget

from split619 import STEP,LIMIT,SEED

PLAN=fit.DATA/"phase619-coverage-20261216-011739"
SHA="9131e76ae780e747adab43a710cdf39daa96032a27822c367e5337f76e4efde1"
SPLIT="05f8640d9a76b84d46dcbedd48c683403ce67ae0b738eb23110600b783b032c9"
PRIOR="196be70266bf7d8dacb1add202d9dd89b05f28c358c4b51fb00b09c1cbf3a51e"
KERNEL="581bbcca9c28020b87dd77745828f745dad79810278e467dab7acb615b672db4"


def observe(exe,packet,goal,gap):
    height,width=gap.shape
    data=np.dstack((goal,gap)).astype("<f8").tobytes()+packet.astype("<f8").tobytes()
    job=subprocess.run([exe,str(width),str(height),"1"],input=data,stdout=subprocess.PIPE,
                           timeout=60,check=True,stderr=subprocess.PIPE)
    payload=job.stdout
    boxes,fragments=map(int,job.stderr.split())
    check(0<=fragments<=boxes<=48000000,"Work cap")
    n=width*height*3
    check(len(payload)==n+350000*40,"Observer layout")
    rgb=np.frombuffer(payload,np.uint8,n).reshape(height,width,3)
    scores=np.frombuffer(payload,"<f8",offset=n).reshape(-1,5)
    check(np.isfinite(scores).all(),"Derivative")
    return rgb,scores,dict(boxes=boxes,fragments=fragments)


def compile_observer(out):
    exe=out/"observer"
    subprocess.run(["/usr/bin/clang++","-std=c++17","-O3","-ffp-contract=off",p.ROOT/"opacity620.cpp",
                    "-o",exe],timeout=60,check=True)
    packet=np.array([[0,0,1,0,1,1,1,1,0,0,.6,1,1],[0,0,1,0,1,1,1,0,1,0,.5,0,1]])
    goal=np.array([[[78.,125.,0.]]])
    rgb,v,_=observe(exe,packet,goal,np.ones((1,1)))
    e=(goal-rgb).ravel()
    def color(x,y):
        return np.array([255*x*(1-y),255*y,0])
    for j,(dx,dy) in enumerate(((0,1e-5),(1e-5,0))):
        d=(color(.6+dx,.5+dy)-color(.6-dx,.5-dy))/2e-5
        check(np.allclose(v[j],[[.5,.3][j],d@e,d@d,d@e,d@d],rtol=1e-8),"Gradient smoke")
    return exe


def parent(scene):
    entry,=[e for e in m.read(m.RC/"report.json",m.RC_PIN)["scenes"] if e["scene"]==scene]
    path=m.RC/(scene+".bin")
    pin(path,entry["binary"])
    a=np.fromfile(path,"<f4").reshape(350000,16)
    p.validate(a)
    return a,entry["binary"]


def geometry_mask(attr):
    return (attr[:,:,3]>=.25)|(attr[:,:,0]>.05)


def visible(model,args,goal,exe,n):
    packet,idx=t.project(model,*args)
    rgb,attr,_=t.trace(c.BASE/"trace",np.column_stack((packet,idx,np.zeros(len(idx)))),n,1024,576)
    original,summary=p.ablate.raster(c.BASE/"cpu",model,*args)
    check(np.array_equal(original,rgb),"Parent RGB")
    gap=geometry_mask(attr)
    check(gap.any(),"Empty gap")
    return packet,idx,original,summary,gap


def forecast(exe,scene,views,a,n,geom,out):
    records=[]
    totals=np.zeros((len(a),5))
    counts=np.zeros(len(a),int)
    votes=counts.copy()
    for i in views:
        check(i in s.TRAIN,"Fit split")
        args,goal,identity=c.frame(scene,i)
        packet,idx,rgb,summary,gap=visible(a,args,goal,exe,n)
        uv=packet[:,:2]
        slots=np.flatnonzero((idx>=n)&(idx<c.SHELL)&(packet[:,10]>=.04)&(packet[:,10]<=.90)&
                           (uv>=0).all(1)&(uv<[1024,576]).all(1)&(np.linalg.norm(a[idx,:3],axis=1)<5.9))
        stable,median,registered=h.support(geom,i,uv[slots])
        _,depth=s.project(geom[1][i],a[idx[slots],:3])
        eligible=slots[stable&(np.abs(depth/median-1)<=.05)]
        flags=np.zeros(len(idx))
        flags[eligible]=1
        observed,v,work=observe(exe,np.column_stack((packet,idx,flags)),goal,gap)
        check(np.array_equal(observed,rgb),"Derivative RGB")
        good=v[:,0]>=.05
        gap_gain=2*v[:,1]-STEP*v[:,2]
        gain=2*v[:,3]-STEP*v[:,4]
        counts+=good
        votes+=good&(gap_gain>0)&(gain>0)
        totals[good]+=v[good]
        records.append(dict(camera=i,target=identity,tracks=registered,eligible=len(eligible),
                            supported=int(good.sum()),gap=int(gap.sum()),**work,**summary))
        budget(out)
    pool=np.flatnonzero(counts>=2)
    gap_gain=2*totals[:,1]-STEP*totals[:,2]
    gain=2*totals[:,3]-STEP*totals[:,4]
    positive=pool[(votes[pool]>=2)&(gap_gain[pool]>0)&(gain[pool]>0)]
    order=np.argsort(-gap_gain[positive],kind="stable")
    ids=positive[order[:min(LIMIT,len(pool)//2)]]
    return dict(pool=pool.tolist(),votes=votes[pool].tolist(),counts=counts[pool].tolist(),
                gains=gap_gain[pool].tolist(),overall=gain[pool].tolist(),rows=ids.tolist(),
                qualified=len(positive),records=records)


def verify(a,b,n,rows):
    p.validate(b)
    ids=np.array(rows,dtype=int)
    check(len(rows)<=LIMIT and np.all((ids>=n)&(ids<c.SHELL)) and
          np.all((a[ids,7]>=.04)&(a[ids,7]<=.90)),"Opacity eligibility")
    check(a[:,:7].tobytes()==b[:,:7].tobytes() and a[:,8:].tobytes()==b[:,8:].tobytes() and
          np.array_equal(np.flatnonzero(a[:,7]!=b[:,7]),np.sort(ids)) and
          np.array_equal(b[ids,7],a[ids,7]+STEP),"Protected fields")
    return ids


def save(a,n,rows,path):
    b=a.copy()
    b[np.array(rows,dtype=int),7]+=STEP
    verify(a,b,n,rows)
    with path.open("xb") as f:
        b.tofile(f)
    return digest(path)


def make_candidate(out,plan):
    exe=compile_observer(out)
    results={}
    for scene,case in plan["cameras"].items():
        a,sha=parent(scene)
        geom=h.geometry(scene)
        n=len(geom[0])
        check(np.array_equal(geom[0],a[:n,:3]),"Sparse registration")
        entry=forecast(exe,scene,case["train"],a,n,geom,out)
        entry.update(sparse=n,parent=sha,binary=save(a,n,entry["rows"],out/(scene+".bin")))
        print(scene,len(entry["pool"]),entry["qualified"],len(entry["rows"]),flush=True)
        results[scene]=entry
    return dict(scenes=results,observer=digest(exe),prepared_reads=32)


def make_shuffle(out,train):
    results={}
    for scene,entry in train["scenes"].items():
        a,sha=parent(scene)
        check(sha==entry["parent"],"Control parent")
        available=np.setdiff1d(entry["pool"],entry["rows"]).astype(int)
        ids=np.random.default_rng(SEED).permutation(available)[:len(entry["rows"])].tolist()
        check(not set(ids)&set(entry["rows"]) and len(ids)==len(entry["rows"]),"Shuffle")
        results[scene]=dict(binary=save(a,entry["sparse"],ids,out/(scene+".bin")),parent=sha,rows=ids,
                            seed=SEED,eligible=len(available))
        print(scene,len(ids),"disjoint",flush=True)
    return dict(scenes=results,prepared_reads=0)


def score(scene,plan,history,root,out):
    exe=root/"620"/"observer"
    pin(exe,history[620]["observer"])
    a,sha=parent(scene)
    models=[a]
    n=history[620]["scenes"][scene]["sparse"]
    for phase in (620,621):
        entry=history[phase]["scenes"][scene]
        path=root/str(phase)/(scene+".bin")
        pin(path,entry["binary"])
        check(sha==entry["parent"],"Parent")
        b=np.fromfile(path,"<f4").reshape(350000,16)
        verify(a,b,n,entry["rows"])
        models.append(b)
    records=[]
    for i in plan["cameras"][scene]["test"]:
        check(i in s.HELD,"Score split")
        args,goal,identity=c.frame(scene,i)
        original,ids,rgb,proof,gap=visible(a,args,goal,exe,n)
        values=[]
        for arm,b in zip(("parent","fit","shuffle"),models,strict=True):
            if arm=="parent":
                packet=original
                rendered=rgb
                summary=proof
            else:
                packet,order=t.project(b,*args)
                check(np.array_equal(ids,order) and np.array_equal(original[:,:10],packet[:,:10]),"Footprint")
                rendered,summary=p.ablate.raster(c.BASE/"cpu",b,*args)
            observed,_,work=observe(exe,np.column_stack((packet,ids,np.zeros(len(ids)))),goal,gap)
            check(np.array_equal(observed,rendered),"Score observer")
            metrics=t.ref.metrics(rendered,goal)
            path=out/f"{scene}-{i}-{arm}.png"
            with path.open("xb") as f:
                c.Image.fromarray(rendered).save(f,format="PNG",compress_level=1)
            values.append(dict(arm=arm,png=digest(path),psnr=metrics["psnr"],mse=metrics["mse"],
                        ssim=metrics["ssim"],local_abs=float(np.abs(rendered[gap]-goal[gap]).sum()/255),
                        changed=int(np.any(rendered!=rgb,axis=2).sum()),**summary,**work))
        check(len({v["boxes"] for v in values})==1,"Box area")
        records.append(dict(camera=i,target=identity,mask=c.sha256(gap).hexdigest(),
                            mask_pixels=int(gap.sum()),scores=values))
        budget(out)
    check(len(records)==12,"Completeness")
    return dict(scene=scene,records=records,prepared_reads=len(records))


def decision(history):
    results=[]
    for phase in (622,623):
        records=history[phase]["records"]
        scene=history[phase]["scene"]
        mse,ssim,local=[np.array([[a[k] for a in v["scores"]] for v in records])
                         for k in ("mse","ssim","local_abs")]
        psnr=-10*np.log10(mse.mean(0))
        ss=ssim.mean(0)
        wins=int((mse[:,1]<mse[:,0]).sum())
        local=local.sum(0)/(3*sum(v["mask_pixels"] for v in records))
        count=len(history[620]["scenes"][scene]["rows"])
        gates=dict(sufficient=count>0,mask=min(v["mask_pixels"] for v in records)>=128,
                   global_psnr=bool(psnr[1]>=psnr[0]+.04),ssim=bool(ss[1]>=ss[0]),
                   wins=wins>=8,local_mae=bool(local[1]<=.97*local[0]),
                   shuffle_psnr=bool(psnr[1]>psnr[2]),shuffle_local=bool(local[1]<local[2]))
        results.append(dict(scene=scene,count=count,psnr=psnr.tolist(),ssim=ss.tolist(),
                    local=local.tolist(),wins=wins,gates=gates,accepted=all(gates.values())))
    print(results,flush=True)
    return dict(results=results,prepared_reads=0,
                disposition="CONTINUE" if all(v["accepted"] for v in results) else "REJECT")


def main(root,phase,previous):
    signal.alarm(180)
    start=monotonic()
    os.umask(0o077)
    if phase==620:
        root.mkdir(mode=0o700)
    out=root/str(phase)
    out.mkdir(mode=0o700)
    budget(out)
    pin(p.ROOT/"coverage618.py",PRIOR)
    pin(p.ROOT/"split619.py",SPLIT)
    pin(p.ROOT/"opacity620.cpp",KERNEL)
    h.verify()
    control=m.read(PLAN/"report.json",SHA)
    check(control["script"]==SPLIT and control["status"]=="PASS","Camera plan")
    source=digest(Path(__file__))
    history={}
    current=previous
    for j in range(phase-1,619,-1):
        rec=m.read(root/str(j)/"report.json",current)
        check(rec["phase"]==j and rec["status"]=="PASS" and rec["script"]==source,"History")
        history[j]=rec
        current=rec["previous"]
    check(current==SHA,"Chain")
    if phase==620:
        result=make_candidate(out,control)
    elif phase==621:
        result=make_shuffle(out,history[620])
    elif phase in (622,623):
        result=score("room" if phase==622 else "kitchen",control,history,root,out)
    else:
        result=decision(history)
    budget(out)
    check(monotonic()-start<180 and sum(f.stat().st_size for f in out.iterdir())<128<<20,"Resource")
    fit.write(out/"report.json",dict(status="PASS",phase=phase,previous=previous,script=source,
              rc=m.RC_PIN,pack=p.PACK_SHA,split=SHA,kernel=KERNEL,raw_reads=0,dev_reads=0,final_reads=0,
              elapsed=monotonic()-start,rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
              scope="1024x576 P614 CPU. Training diagnostics, shared calibration and parent.",**result))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out",type=Path,required=True)
    cli.add_argument("--phase",type=int,choices=range(620,625),required=True)
    cli.add_argument("--previous",required=True)
    args=cli.parse_args()
    main(args.out,args.phase,args.previous)

