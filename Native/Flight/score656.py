"""P656. Paired offscreen Kitchen quality on the exact P655 training probes."""
import argparse
from hashlib import sha256
import os
from pathlib import Path
import resource
import signal
from time import monotonic
import layer655 as v
from layer655 import l,q,z,s,p,fit,np,Image,W,H,check,pin,digest,budget

ROOT=fit.DATA/"phase655-layer-20261216-021649"
PIN="43175d0e80ba9873b8baaaa9d30d2604c1415077fa27260f77d18edb4413c43f"
CAMS=[90,49,46,51,53,55]
MOTION=[0,45,90,135]
Y=np.array([.2126,.7152,.0722])


def receipt(pair,binary,cameras):
    directory,key=pair
    folder=Path(directory)
    r=z.m.read(folder/"receipt.json",key)
    check(r["status"]=="PASS" and r["exit_code"]==0 and r["lock_events"][-1]["event"]=="owner_closed","Admission")
    files=r["inventory"]["files"]
    check(files["Library/kitchen.bin"]==binary and files["Library/kitchen.json"]==cameras,"Library")
    frames=folder/"frames"
    stats=z.m.read(frames/"stats.json",r["stats_sha256"])
    check(stats["scene"]=="kitchen" and (stats["width"],stats["height"])==(W,H)
          and stats["anchors"]==CAMS and stats["points"]==350000,"Camera identity")
    check(len(stats["ms"])==len(stats["area"])==180 and max(stats["area"])<=48000000,"Work")
    expected={f"{i}.bgra" for i in CAMS}|{f"motion-{i}.bgra" for i in MOTION}
    check(stats["hashes"]==r["outputs"]["hashes"] and set(stats["hashes"])==expected,"Capture list")
    return frames,stats["hashes"],files


def image(source,name):
    frames,pins,_=source
    path=frames/name
    check(not path.is_symlink() and path.stat().st_size==W*H*4,"Frame size")
    raw=path.read_bytes()
    check(sha256(raw).hexdigest()==pins[name],"Frame pin")
    pixels=np.frombuffer(raw,np.uint8).reshape(H,W,4)
    check((pixels[:,:,3]==255).all(),"BGRA alpha")
    return pixels[:,:,2::-1].copy()


def probes(row,points,labels,geom,grid,parent,exe):
    i=row["camera"]
    uv,expected=z.s.project(geom[1][i],points)
    hd=np.rint((uv+.5)*(W/1024)-.5).astype(int)
    inside=(hd>=0).all(1)&(hd<[W,H]).all(1)&(expected>.04)
    flat=hd[:,1]*W+hd[:,0]
    _,idx=np.unique(flat[inside],return_index=True)
    chosen=np.flatnonzero(inside)[idx]
    xy=(hd[chosen]+.5)*(1024/W)-.5
    d,stable,witness,_=l.reference(geom,i,xy)
    keep=stable&witness&(np.abs(d-expected[chosen])<=.05*expected[chosen])
    queries=np.column_stack((flat[chosen][keep],d[keep]))
    labels=labels[chosen][keep]
    check(sha256(queries.tobytes()+labels.tobytes()).hexdigest()==row["mask"],"Mask drift")
    _,raw=p.target(grid,i)
    target=fit.sample(raw,xy[keep]+[0,(len(raw)-576)/2])
    _,weights,_,proof=v.render(i,parent,grid,queries,target,labels,exe)
    check(proof==row["arms"][0]["proof"],"CPU replay")
    valid=(weights[:,2]>=.10)&(weights[:,1]<=.10)&(weights[:,3]+weights[:,4]>=.10)
    shift=weights[:,14:17]-(weights[:,3:4]+weights[:,4:5])*weights[:,11:14]/np.maximum(1e-12,weights[:,2:3])
    norm=np.linalg.norm(shift,axis=1)
    valid&=norm>1e-8
    direction=shift/np.maximum(norm[:,None],1e-8)
    loc=queries[:,0].astype(int)
    # Fixed two-pixel horizontal and vertical pairs inside a certified region.
    index=np.full(H*W,-1,int)
    index[loc]=np.arange(len(loc))
    edges=[]
    for offset,inside in ((2,loc%W<W-2),(2*W,loc//W<H-2)):
        start=np.flatnonzero(inside)
        end=index[loc[start]+offset]
        both=(end>=0)&(labels[start]==labels[end])
        edges.append(np.column_stack((start[both],end[both])))
    return loc,labels,target.astype(float),valid,direction,np.vstack(edges).T


def measured(frame,probe):
    loc,labels,target,valid,direction,edges=probe
    sample=frame.reshape(-1,3)[loc].astype(float)
    residual=sample-target
    mae=np.abs(residual).mean(1)
    # Positive residual along the parent CPU rear mixture direction. No native depth reconstruction.
    proxy=np.maximum(0,(residual*direction).sum(1))
    left,right=edges
    dy=(sample[left]-sample[right])@Y
    gt=(target[left]-target[right])@Y
    rows=[]
    for k in range(1,7):
        region=labels==k
        paired=region&valid
        local=labels[left]==k
        rows.append([int(region.sum()),float(mae[region].sum()),int(paired.sum()),float(proxy[paired].sum()),
                     int(local.sum()),float(((dy[local]-gt[local])**2).sum()),
                     float((dy[local]**2).sum()),float((gt[local]**2).sum())])
    return rows


def motion(sources):
    rows=[]
    prev=None
    for i in MOTION:
        pair=[image(src,f"motion-{i}.bgra").astype(np.float32) for src in sources]
        luma=[x@Y for x in pair]
        rms=[float(np.sqrt(sum(np.diff(x,axis=k).var() for k in (0,1)))) for x in luma]
        check(min(rms)>0,"No texture")
        temporal=None if prev is None else [float(np.abs(a-b).mean()) for a,b in zip(pair,prev)]
        rows.append(dict(frame=i,between=float(np.abs(pair[0]-pair[1]).mean()),gradient=rms,
                         strength=rms[1]/rms[0],temporal=temporal))
        prev=pair
    changes=np.mean([r["temporal"] for r in rows[1:]],axis=0)
    return dict(frames=rows,mean_changes=changes.tolist(),texture=min(r["strength"] for r in rows)>=.98,
                temporal=bool(changes[1]<=1.05*changes[0]))


def decide(records,route):
    test=[r for r in records if r["camera"] in v.TEST]
    data=np.array([r["regions"] for r in test])
    check(data.shape==(4,2,6,8) and np.all(data[:,:,:,0]>=128),"Coverage")
    pooled=data.sum(0)
    means=pooled[:,:,1]/pooled[:,:,0]
    masses=pooled[:,:,2]
    proxy=pooled[:,:,3]/np.maximum(1,masses)
    counts=pooled[:,:,4]
    edge=np.sqrt(pooled[:,:,5]/np.maximum(1,counts))
    sharp=np.sqrt(pooled[:,:,6]/np.maximum(1,counts))
    target=np.sqrt(pooled[:,:,7]/np.maximum(1,counts))
    total=data[:,:,:3,1].sum(2)
    wins=int((total[:,1]<total[:,0]).sum())
    gates=dict(wins=wins>=3,psnr=all(r["global_scores"][1]["psnr"]>=r["global_scores"][0]["psnr"]-.01 for r in test),
               ssim=all(r["global_scores"][1]["ssim"]>=r["global_scores"][0]["ssim"]-.0002 for r in test),
               route_texture=route["texture"],route_temporal=route["temporal"])
    for k,label in enumerate(v.NAMES):
        gates[label]=bool(means[1,k]<=means[0,k]*(.98 if k in (1,2) else 1.005))
        if k<3:
            gates[label+"_edge"]=bool(counts[0,k]>0 and edge[1,k]<=edge[0,k]*1.01)
        if k in (1,2):
            gates[label+"_proxy"]=bool(masses[0,k]>0 and proxy[1,k]<=proxy[0,k])
    return dict(disposition="CONTINUE" if all(gates.values()) else "REJECT",wins=wins,gates=gates,
                mae=means.tolist(),proxy=proxy.tolist(),proxy_count=masses[0].tolist(),edge=edge.tolist(),
                edge_count=counts[0].tolist(),strength=sharp.tolist(),target_strength=target[0].tolist())


def main(parent,fit_pair,out):
    signal.alarm(180)
    start=monotonic()
    os.umask(0o077)
    out.mkdir(mode=0o700)
    budget(out)
    for file,expected in [(v,"77451da4fdac9da45c93eb09d0a794c1b6789c62d498307bc6957958648a71e7"),
                          (l,"1491d0d26870d2b972a911726ab95315ed1fe6ca5dbfdc5ea95a2bf26e42840a"),
                          (q,"fad5d6f625a245277bc81cf7bfcd83d81f788003fb2f68040a59359c24ea6404"),
                          (z,"426eded7bd46ca39e3d91b926ef8a5eb7aabb49ca50880c553cc06eb263aa459"),
                          (v.rim,"4ed71f27115d4c4796737d031761d5ce15ac3907e0ff5df9a82f67712212ca58"),
                          (z.h,z.SOURCE)]:
        pin(Path(file.__file__),expected)
    z.h.verify()
    history=z.m.read(q.BASE/"report.json",q.HIST)
    pin(q.BASE/"smooth",history["binary"])
    prior=z.m.read(ROOT/"report.json",PIN)
    check(prior["disposition"]=="CONTINUE","CPU gate")
    seal=z.m.read(ROOT/"fit.json",prior["fit"])
    exe=ROOT/"layer"
    pin(exe,prior["exe"])
    report=z.m.read(v.ROOT/"report.json",v.PROOF)
    file=v.ROOT/"layers-49.npz"
    pin(file,report["results"][0]["maps"])
    with np.load(file,allow_pickle=False) as d:
        points,labels=d["points"],d["labels"]
    rc=z.m.read(s.RC/"report.json",s.RC_PIN)
    entry,=[e for e in rc["scenes"] if e["scene"]=="kitchen"]
    pin(s.RC/"kitchen.bin",entry["binary"])
    model=np.fromfile(s.RC/"kitchen.bin","<f4").reshape(350000,16)
    pin(ROOT/"fit.bin",seal["binaries"]["fit"])
    sources=[receipt(pair,binary,entry["cameras"]) for pair,binary in
             [(parent,entry["binary"]),(fit_pair,seal["binaries"]["fit"])]]
    for name in ("Library/room.bin","Library/room.json"):
        check(sources[0][2][name]==sources[1][2][name],"Room changed")
    geom=z.h.geometry("kitchen")
    grid=p.inputs("kitchen",1024)
    records=[]
    for i in CAMS:
        _,raw=p.target(grid,i)
        frames=[image(src,f"{i}.bgra") for src in sources]
        scores=[s.score(Image.fromarray(frame),raw) for frame in frames]
        entry=dict(camera=i,global_scores=scores)
        if i in v.TEST:
            row,=[r for r in prior["results"] if r["camera"]==i]
            probe=probes(row,points,labels,geom,grid,model,exe)
            entry.update(mask=row["mask"],regions=[measured(frame,probe) for frame in frames])
        records.append(entry)
        budget(out)
    route=motion(sources)
    result=decide(records,route)
    print(result,flush=True)
    budget(out)
    fit.write(out/"report.json",dict(status="PASS",script=digest(Path(__file__)),previous=PIN,
              native=[parent[1],fit_pair[1]],names=v.NAMES,records=records,route=route,
              arms=["parent","fit"],prepared_reads=14,raw_reads=0,dev_reads=0,final_reads=0,
              elapsed=monotonic()-start,rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
              scope="P655 masks, rounded native color, CPU parent leakage direction only. Motion has no target.",
              **result))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--parent",nargs=2,required=True)
    cli.add_argument("--candidate",nargs=2,required=True)
    cli.add_argument("--out",type=Path,required=True)
    args=cli.parse_args()
    main(args.parent,args.candidate,args.out)

