"""P655 localized opacity. Diagnostic CPU assets under a new private directory only."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import resource
import signal
import subprocess
from time import monotonic
import layer654 as l
from layer654 import q,z,rim,s,p,fit,np,Image,W,H,check,pin,digest,budget

ROOT=fit.DATA/"phase654-layer-20261216-021354"
PROOF="07312dbc02ba991f0351f405b6df3c51e2e0680873d177d75937e3e33c1f4016"
KERNEL="2834855ffa4911344ccc39a6080c473d0c78bce592b9baf0de17459e6596b276"
FIT=[49,50,48]
TEST=[46,51,53,55]
STEP=.0625
SEED=204655
NAMES=list(l.POLY)


def build(out):
    src=p.ROOT/"layer655.cpp"
    pin(src,KERNEL)
    exe=out/"layer"
    subprocess.run(["/usr/bin/clang++","-std=c++17","-O3","-ffp-contract=off",src,"-o",exe],
                   timeout=60,check=True)
    test=np.array([[0,0,1,0,1,1,1,1,0,0,.5,k,d] for k,d in [(330001,4),(1,2),(2,1),(3,.5)]])
    rgb,v,score,_=observe(exe,test,np.array([[0,1]]),np.array([[250.,0.,0.]]),np.ones(1),1,1)
    check(np.allclose(v[0,:6],[.0625,.5,.25,.125,.0625,.5]),"Layer smoke")
    derivative=255*.5*.25
    check(np.allclose(score[2],[.25,0,0,0,(250-rgb[0])*derivative,derivative**2]),"Derivative smoke")
    return exe


def observe(exe,packet,queries,target,labels,w,h):
    bundle=(queries,np.column_stack((target,labels)),packet)
    run=subprocess.run([exe,str(w),str(h),str(len(queries))],
                       input=b"".join(x.astype("<f8").tobytes() for x in bundle),
                       capture_output=True,timeout=60,check=True)
    offset=350000*6*8
    n=offset+w*h*3
    check(len(run.stdout)==n+len(queries)*17*8,"Layout")
    score=np.frombuffer(run.stdout,"<f8",350000*6).reshape(350000,6)
    v=np.frombuffer(run.stdout,"<f8",offset=n).reshape(-1,17)
    check(np.isfinite(score).all() and np.allclose(v[:,:5].sum(1),1,atol=1e-10,rtol=0),"Attribution")
    return run.stdout[offset:n],v,score,int(run.stderr)


def render(i,a,grid,queries,target,labels,exe):
    pose,raw=p.target(grid,i)
    cam=pose.copy()
    cam[12:14]*=W/1024
    cam[14:]=(cam[14:]+.5-[512,len(raw)/2])*(W/1024)+[W/2-.5,H/2-.5]
    uv,cov,rgba=s.projected(a,cam)
    info=s.allocate("clipped",uv,cov,rgba)
    packet,area,scale=info
    xyz=(a[:,:3]-cam[9:12])@cam[:9].reshape(3,3).T
    ids=np.flatnonzero((xyz[:,2]>.01)&(a[:,7]>=1/255))
    ids=ids[np.argsort(-xyz[ids,2],kind="stable")]
    sigma=np.sqrt(cov[:,[0,2]])
    extent=np.minimum(np.minimum(128,3.33*sigma),
        (np.sqrt(np.maximum(0,2*np.log(255*rgba[:,3:4])))+.0001)*sigma+.015625)
    ids=ids[((uv+extent>=0)&(uv-extent<=(W-1,H-1))).all(1)]
    check(np.array_equal(a[ids,4:8],packet[:,7:]),"Row order")
    rgb,v,score,boxes=observe(exe,np.column_stack((packet,ids,xyz[ids,2])),queries,target,labels,W,H)
    original,proof=rim.render(q.BASE/"smooth","clipped",info)
    check(rgb==original.tobytes() and boxes==proof["boxes"],"Pixel replay")
    return original,v,score,dict(**proof,rgb=sha256(rgb).hexdigest(),target=sha256(raw).hexdigest())


def frozen(a,b,n,rows):
    ids=np.array(rows,dtype=int)
    check(len(ids)<=1536 and np.all((ids>=n)&(ids<330000)), "Forbidden rows")
    check(a[:,:7].tobytes()==b[:,:7].tobytes() and a[:,8:].tobytes()==b[:,8:].tobytes() and
          np.array_equal(np.flatnonzero(a[:,7]!=b[:,7]),np.sort(ids)) and
          np.array_equal(b[ids,7],a[ids,7]+STEP),"Protected fields")
    p.validate(b)


def stage(a,grid,records,n,exe,out):
    observed=[]
    proofs=[]
    for rec in records:
        i=rec["camera"]
        file=ROOT/f"layers-{i}.npz"
        pin(file,rec["maps"])
        with np.load(file,allow_pickle=False) as d:
            _,values,score,proof=render(i,a,grid,d["queries"],d["target"],d["labels"],exe)
            check(np.array_equal(values,d["values"]),"654 replay")
            if i==49:
                source=d["points"],d["labels"]
        observed.append(score)
        proofs.append(proof)
        budget(out)
    matrix=np.stack(observed)
    predicted=2*matrix[:,:,4]-STEP*matrix[:,:,5]
    selected=[]
    shuffled=[]
    rng=np.random.default_rng(SEED)
    groups=[]
    eligible=(a[:,7]>=.04)&(a[:,7]<=.90)&(matrix[:,:,3].sum(0)==0)
    eligible[:n]=False
    eligible[330000:]=False
    for k,name in enumerate(NAMES[:3]):
        support=matrix[:,:,k]>=.1
        consistent=(matrix[:,:,:3].sum(0)>0).sum(1)==1
        pool=np.flatnonzero(eligible&consistent&(support.sum(0)>=2))
        gain=(predicted*support).sum(0)
        valid=pool[(((predicted>0)&support).sum(0)[pool]>=2)&(gain[pool]>0)]
        count=min(len(pool)//2,512,len(valid))
        ids=valid[np.argsort(-gain[valid],kind="stable")[:count]]
        other=rng.permutation(np.setdiff1d(pool,ids))[:count]
        selected.extend(ids.tolist())
        shuffled.extend(other.tolist())
        groups.append(dict(name=name,pool=pool.tolist(),positive=len(valid),rows=ids.tolist(),
                           controls=other.tolist(),mass=matrix[:,pool,k].tolist(),gain=predicted[:,pool].tolist()))
    check(not set(selected)&set(shuffled) and len(selected)==len(shuffled),"Matching")
    plan=dict(groups=groups,fit=FIT,test=TEST,proofs=proofs,seed=SEED,step=STEP,binaries={})
    for name,rows in (("fit",selected),("shuffle",shuffled)):
        b=a.copy()
        b[np.array(rows,dtype=int),7]+=STEP
        frozen(a,b,n,rows)
        path=out/(name+".bin")
        with path.open("xb") as f:
            b.tofile(f)
        plan["binaries"][name]=digest(path)
    file=out/"fit.json"
    fit.write(file,plan)
    seal=digest(file)
    fit.write(out/"seal.json",dict(sha256=seal))
    print("sealed",seal,[(len(g["pool"]),len(g["rows"])) for g in groups],flush=True)
    return plan,seal,source


def evaluate(i,source,geom,grid,models,exe,out):
    points,labels=source
    uv,expected=z.s.project(geom[1][i],points)
    hd=np.rint((uv+.5)*(W/1024)-.5).astype(int)
    inside=(hd>=0).all(1)&(hd<[W,H]).all(1)&(expected>.04)
    flat=hd[:,1]*W+hd[:,0]
    _,idx=np.unique(flat[inside],return_index=True)
    chosen=np.flatnonzero(inside)[idx]
    xy=(hd[chosen]+.5)*(1024/W)-.5
    d,stable,witness,wids=l.reference(geom,i,xy)
    keep=stable&witness&(np.abs(d-expected[chosen])<=.05*expected[chosen])
    queries=np.column_stack((flat[chosen][keep],d[keep]))
    labels=labels[chosen][keep]
    mask=sha256(queries.tobytes()+labels.tobytes()).hexdigest()
    _,raw=p.target(grid,i)
    target=fit.sample(raw,xy[keep]+[0,(len(raw)-576)/2])
    count=[int((labels==k).sum()) for k in range(1,7)]
    record=dict(camera=i,projected=len(chosen),counts=count,witnesses=len(np.unique(wids[keep])),mask=mask,arms=[])
    if min(count)<128:
        return record
    for name,model in models.items():
        image,v,_,proof=render(i,model,grid,queries,target,labels,exe)
        metrics=s.score(image,raw)
        rgb=np.asarray(image).reshape(-1,3)[queries[:,0].astype(int)]
        error=np.abs(rgb.astype(float)-target).mean(1)
        stats=[]
        for k in range(1,7):
            chosen=labels==k
            stats.append([float(vv[chosen].sum()) for vv in (error,v[:,5],v[:,3]+v[:,4],v[:,1])])
        record["arms"].append(dict(name=name,proof=proof,metrics=metrics,sums=stats))
        budget(out)
    return record


def decision(results,plan):
    if any(min(r["counts"])<128 for r in results) or any(not g["rows"] for g in plan["groups"]):
        return dict(disposition="INSUFFICIENT")
    counts=np.array([r["counts"] for r in results])
    sums=np.array([[a["sums"] for a in r["arms"]] for r in results])
    avg=sums.sum(0)/counts.sum(0)[None,:,None]
    wins=int((sums[:,1,:3,0].sum(1)<sums[:,0,:3,0].sum(1)).sum())
    parent,test,control=avg
    gates=dict(wins=wins>=3,shuffle=bool(sums[:,1,:3,0].sum()<sums[:,2,:3,0].sum()),
               global_psnr=all(r["arms"][1]["metrics"]["psnr"]>=r["arms"][0]["metrics"]["psnr"]-.01 for r in results),
               global_ssim=all(r["arms"][1]["metrics"]["ssim"]>=r["arms"][0]["metrics"]["ssim"]-.0002 for r in results))
    for k,name in enumerate(NAMES):
        if k in (1,2):
            gates[name]=bool(test[k,0]<=.98*parent[k,0] and test[k,1]>parent[k,1] and
                             test[k,2]<parent[k,2] and test[k,3]<=parent[k,3]+.001)
        else:
            gates[name]=bool(test[k,0]<=1.005*parent[k,0])
    return dict(disposition="CONTINUE" if all(gates.values()) else "REJECT",gates=gates,wins=wins,
                fields=["mae","surface_alpha","deeper_plus_shell","front"],regions=NAMES,means=avg.tolist())


def main(out):
    signal.alarm(180)
    start=monotonic()
    os.umask(0o077)
    out.mkdir(mode=0o700)
    budget(out)
    for path,value in [(Path(l.__file__),"1491d0d26870d2b972a911726ab95315ed1fe6ca5dbfdc5ea95a2bf26e42840a"),
                       (Path(q.__file__),"fad5d6f625a245277bc81cf7bfcd83d81f788003fb2f68040a59359c24ea6404"),
                       (Path(z.__file__),"426eded7bd46ca39e3d91b926ef8a5eb7aabb49ca50880c553cc06eb263aa459"),
                       (Path(rim.__file__),"4ed71f27115d4c4796737d031761d5ce15ac3907e0ff5df9a82f67712212ca58"),
                       (Path(z.h.__file__),z.SOURCE)]:
        pin(path,value)
    z.h.verify()
    history=z.m.read(q.BASE/"report.json",q.HIST)
    pin(q.BASE/"smooth",history["binary"])
    rc=z.m.read(s.RC/"report.json",s.RC_PIN)
    entry,=[x for x in rc["scenes"] if x["scene"]=="kitchen"]
    path=s.RC/"kitchen.bin"
    pin(path,entry["binary"])
    a=np.fromfile(path,"<f4").reshape(350000,16)
    p.validate(a)
    grid=p.inputs("kitchen",1024)
    geom=z.h.geometry("kitchen")
    n=len(geom[0])
    check(np.array_equal(a[:n,:3],geom[0]),"Registration")
    prev=z.m.read(ROOT/"report.json",PROOF)
    check([r["camera"] for r in prev["results"]]==FIT and not set(TEST)&set(FIT) and
          set(TEST)<=set(z.s.TRAIN),"Split")
    exe=build(out)
    plan,seal,source=stage(a,grid,prev["results"],n,exe,out)
    models={"parent":a}
    for name,value in plan["binaries"].items():
        file=out/(name+".bin")
        pin(file,value)
        models[name]=np.fromfile(file,"<f4").reshape(350000,16)
    results=[]
    for i in TEST:
        row=evaluate(i,source,geom,grid,models,exe,out)
        print(i,row["counts"],flush=True)
        results.append(row)
    outcome=decision(results,plan)
    print(outcome,flush=True)
    pin(out/"fit.json",seal)
    check(sum(f.stat().st_size for f in out.iterdir())<128<<20,"Output limit")
    fit.write(out/"report.json",dict(status="PASS",script=digest(Path(__file__)),kernel=KERNEL,
              exe=digest(exe),prior=PROOF,fit=seal,rc=s.RC_PIN,pack=p.PACK_SHA,results=results,
              prepared_reads=len(FIT)+sum(1+len(r["arms"]) for r in results),raw_reads=0,
              dev_reads=0,final_reads=0,elapsed=monotonic()-start,
              rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,**outcome))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out",required=True,type=Path)
    main(cli.parse_args().out)

