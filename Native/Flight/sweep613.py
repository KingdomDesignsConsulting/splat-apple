"""Bounded P613 inverse-depth feasibility test. Training subset only, no model updates."""
from pathlib import Path
from hashlib import sha256
import argparse
import json
import os
from time import monotonic
import resource

import progressive as p
from progressive import fit, check, pin, digest, budget, np
from PIL import Image
from scipy.ndimage import map_coordinates, uniform_filter
from scipy.spatial import cKDTree

PROG = "2e160845595349c4d5de67ceff20a38157a427e2488d8426b879f454430fe8cd"
RENDER = fit.DATA/"phase611-rim-20261215-024624"
RENDER_PIN = "560a7b6b06ef53124300f48bc7442c022ff50d05c0623b18b4765f1d28e2030a"
HELD = set(range(2,255,5))
TRAIN = sorted(set(range(255))-HELD)
OFFSETS = np.indices((7,7)).reshape(2,-1)[::-1].T-3
GRID = np.linspace(.8,1.2,65)
ANCHORS = {"room":[138,168],"kitchen":[90,49]}


def luma(image):
    return image.astype(np.float32) @ np.array([.2126,.7152,.0722],np.float32)


def frame(grid,i,reads):
    pose,raw = p.target(grid,i)
    reads.append([i,sha256(raw).hexdigest()])
    return luma(raw)


def project(pose,xyz):
    q=(xyz-pose[9:12]) @ pose[:9].reshape(3,3).T
    return q[...,:2]/np.maximum(q[...,2:3],.001)*pose[12:14]+pose[14:],q[...,2]


def points(pose,uv,depth):
    ray=(uv-pose[14:])/pose[12:14]
    return pose[9:12]+(np.column_stack((ray,np.ones(len(ray)))) @ pose[:9].reshape(3,3))*depth[:,None]


def patches(anchor,other,base,source,xy,depth):
    # Evaluate frontoparallel 7x7 patches at every depth, retaining exact camera rotation.
    offsets=xy[:,None,:]+OFFSETS
    ref=map_coordinates(base,offsets.transpose(2,0,1)[::-1],order=1,mode="nearest")
    uv=(offsets-anchor[14:])/anchor[12:14]
    rays=np.concatenate((uv,np.ones((*uv.shape[:2],1))),axis=2) @ anchor[:9].reshape(3,3)
    rot=other[:9].reshape(3,3).T
    delta=anchor[9:12]-other[9:12]
    q=(rays @ rot)[:,None,:,:]*depth[:,:,None,None]+delta @ rot
    uv=q[...,:2]/np.maximum(q[...,2:],.001)*other[12:14]+other[14:]
    valid=((q[...,2]>.04)&(uv>=0).all(-1)&(uv<np.array(source.shape[::-1])-1).all(-1)).all(-1)
    perp=np.linalg.norm(np.cross(rays[:,24],delta),axis=1)
    valid &= perp[:,None] >= .005*depth*np.sum(rays[:,24]**2,axis=1)[:,None]
    obs=map_coordinates(source,uv.transpose(3,0,1,2)[::-1],order=1,mode="nearest")
    error=np.abs(obs-ref[:,None,:]).mean(-1)
    edge=np.abs(np.diff(obs.reshape(*depth.shape,7,7),axis=-1)-
                np.diff(ref.reshape(len(ref),1,7,7),axis=-1)).mean((-1,-2))
    a=obs-obs.mean(-1,keepdims=True)
    b=ref-ref.mean(-1,keepdims=True)
    denom=np.sqrt((a*a).sum(-1)*(b*b).sum(-1)[:,None])
    ncc=np.clip((a*b[:,None,:]).sum(-1)/np.maximum(1e-5,denom),-1,1)
    return valid,ncc,error,edge


def samples(scene,i,base,grid,render,ids,xyz):
    uv,z=project(grid[0][i],xyz[ids])
    keep=(z>.04)&(uv>=5).all(1)&(uv<np.array(base.shape[::-1])-6).all(1)
    uv,z,ids=uv[keep],z[keep],ids[keep]
    witness=ids%5==0
    check(witness.sum()>4,"No withheld track controls")
    dist=cKDTree(uv[witness]).query(uv)[0]
    usable=(~witness)&(dist>=5)
    check(usable.sum()>=3,"Insufficient disjoint tracks")
    tree=cKDTree(uv[usable])
    local=z[usable]
    # Exact Phase 611 centered targets. A 16-pixel grid separates tested patches.
    pin(RENDER/f"{scene}-{i}-clipped.png",render["png"])
    check(render["target"]==grid[2]["frames"][i],"Anchor training identity")
    with Image.open(RENDER/f"{scene}-{i}-clipped.png") as image:
        old=luma(np.asarray(image.resize((1024,576),Image.Resampling.LANCZOS)))
    top=(len(base)-576)/2
    j=int(top)
    target=(1-top+j)*base[j:j+576]+(top-j)*base[j+1:j+577]
    residual=uniform_filter(np.abs(target-old),7)
    sigma=np.sqrt(np.maximum(0,uniform_filter(target**2,7)-uniform_filter(target,7)**2))
    y,x=np.mgrid[8:568:16,8:1016:16]
    good=(residual[y,x]>=12)&(sigma[y,x]>=8)
    hard=np.column_stack((x[good],y[good]+top))
    rng=np.random.default_rng(613+i)
    hard=hard[rng.permutation(len(hard))[:320]]
    idx=np.flatnonzero(witness)
    test=rng.permutation(idx)[:160]
    xy=np.vstack((uv[test],hard))
    truth=np.r_[z[test],np.zeros(len(hard))]
    d,neighbors=tree.query(xy,k=3)
    near=local[neighbors]
    seed=np.median(near,axis=1)
    ok=(d[:,2]<=64)&(np.ptp(near,axis=1)<=.15*seed)
    stats=dict(textured_weak_total=int(good.sum()),control_sample=len(test),weak_sample=len(hard),
               control_seed=int(np.sum(ok&(truth>0))),weak_seed=int(np.sum(ok&(truth==0))),
               disjoint_track_count=int(usable.sum()))
    return xy[ok],seed[ok],truth[ok],d[ok,0],ids[usable],stats


def fit_anchor(scene,i,xyz,tracks,grid,ids,reads,render):
    poses=grid[0]
    base=frame(grid,i,reads)
    anchor=poses[i]
    xy,seed,truth,dist,usable,stats=samples(scene,i,base,grid,render,ids[i],xyz)
    check(len(xy)>0,"Empty seed")
    rank=[]
    for j in TRAIN:
        shift=np.linalg.norm(poses[j,9:12]-anchor[9:12])
        overlap=len(np.intersect1d(usable,ids[j],assume_unique=True))
        if shift>=.012 and poses[j,6:9]@anchor[6:9]>.75 and overlap>=8:
            rank.append((-overlap,shift,j))
    rank.sort()
    views=[v[2] for v in rank[:5]]
    check(len(views)==5,"Insufficient fit cameras")
    depth=seed[:,None]/GRID
    fits=[]
    for j in views:
        photo=frame(grid,j,reads)
        parts=[patches(anchor,poses[j],base,photo,xy[k:k+64],depth[k:k+64])[:3]
               for k in range(0,len(xy),64)]
        fits.append([np.concatenate(values) for values in zip(*parts)])
    valid,ncc,mae=[np.stack(items) for items in zip(*fits)]
    costs=np.where(valid,1-ncc+mae/100,10.)
    # Three best views select a mode. Require three separate near-mode minima.
    robust=np.sort(costs,axis=0)[:3].mean(0)
    mode=np.argmin(robust,axis=1)
    idx=np.arange(len(xy))
    separated=np.abs(np.arange(len(GRID))-mode[:,None])>4
    gap=np.min(np.where(separated,robust,20.),axis=1)-robust[idx,mode]
    support=valid[:,idx,mode]&(ncc[:,idx,mode]>=.7)&(mae[:,idx,mode]<=20)
    agree=np.abs(np.argmin(costs,axis=2)-mode)<=3
    votes=np.sum(agree&support,axis=0)
    refined=depth[idx,mode]
    proposed=points(anchor,xy,refined)
    # Corroborate in fit cameras with distinct control-excluded sparse tracks.
    count=np.zeros(len(xy),int)
    for k,j in enumerate(views):
        uv,z=project(poses[j],xyz[ids[j]])
        good=(z>.04)&(ids[j]%5!=0)
        query,d=project(poses[j],proposed)
        near,rows=cKDTree(uv[good]).query(query,k=3)
        measured=z[good][rows]
        count+=(agree[k]&support[k]&(near[:,2]<=48)&(np.ptp(measured,axis=1)<=.15*d)&
                (np.abs(np.median(measured,axis=1)-d)<=.08*d))
    accepted=np.ones(len(xy),bool)
    gates={}
    for key,mask in [("interior",(mode>0)&(mode<64)),("unique",gap>=.005),
                     ("agreement",votes>=3),("tracks",count>=1)]:
        accepted &= mask
        gates[key]=int(accepted.sum())
    stats.update(views=views,gates=gates)
    # Never substitute a failed estimate for the prior.
    return dict(scene=scene,anchor=i,stats=stats,xy=xy.tolist(),seed=seed.tolist(),truth=truth.tolist(),
                nearest_px=dist.tolist(),votes=votes.tolist(),track_votes=count.tolist(),
                depth=np.where(accepted,refined,seed).tolist(),accepted=accepted.tolist())


def fit_all(out,start):
    reads={}
    rows=[]
    controls=json.loads((RENDER/"report.json").read_bytes())["records"]
    for scene in ANCHORS:
        xyz,_,poses,tracks,_=fit.load(scene,False)
        grid=p.inputs(scene,1024)
        check(np.array_equal(grid[0][:,:12],poses[:,:12]),"Map registration")
        seen=np.bincount(np.concatenate([tracks[j] for j in TRAIN]),minlength=len(xyz))
        ids={j:tracks[j][seen[tracks[j]]>=2] for j in TRAIN}
        reads[scene]=[]
        for i in ANCHORS[scene]:
            check(i in TRAIN,"Scoring camera in fit")
            render,=[r for r in controls if r["scene"]==scene and r["arm"]=="clipped" and r["view"]==i]
            row=fit_anchor(scene,i,xyz,tracks,grid,ids,reads[scene],render)
            rows.append(row)
            print(scene,i,row["stats"],flush=True)
            check(monotonic()-start<180 and all(j in TRAIN for j,_ in reads[scene]),"Pilot budget")
            budget(out)
    fit.write(out/"proposals.json",dict(reads=reads,anchors=rows,pack=p.PACK_SHA,render=RENDER_PIN))


def summary(values):
    return None if len(values)==0 else dict(n=len(values),mean=float(np.mean(values)),
              median=float(np.median(values)),p90=float(np.quantile(values,.9)))


def score(row,grid,reads):
    poses=grid[0]
    i=row["anchor"]
    a=poses[i]
    base=frame(grid,i,reads)
    xy=np.array(row["xy"])
    truth=np.array(row["truth"])
    ok=np.array(row["accepted"])
    depth=np.column_stack((row["seed"],row["depth"]))
    result=dict(scene=row["scene"],anchor=i,stats=row["stats"])
    control=truth>0
    for name,mask in [("all",control),("pass",ok&control)]:
        err=np.abs(depth[mask]/truth[mask,None]-1)
        result["track_"+name]=[dict(error=summary(e),bad10=int(np.sum(e>.10))) for e in err.T]
    # Reserve two nearby cameras from the 51 withheld training cameras. Neither
    # the fit-set overlap ranking nor the prior inspected their image values.
    rank=sorted((np.linalg.norm(a[9:12]-poses[j,9:12])+1-a[6:9]@poses[j,6:9],j) for j in HELD)
    views=[j for _,j in rank[:2]]
    result["score_views"]=views
    data=[patches(a,poses[j],base,frame(grid,j,reads),xy,depth) for j in views]
    valid,ncc,mae,edge=[np.concatenate(group) for group in zip(*data)]
    paired=valid.all(1)
    for label,cond in [("weak",~control),("gap",(~control)&(np.array(row["nearest_px"])>16)),
                       ("supported",(~control)&(np.array(row["nearest_px"])<=16))]:
        mask=np.tile(cond,2)
        result[label]=dict(total=int(cond.sum()),accepted=int(np.sum(cond&ok)),
                           invalid_pairs=int(np.sum(mask&~paired)))
        for name,elig in [("all",mask),("pass",mask&np.tile(ok,2))]:
            use=elig&paired
            result[label][name]=dict(pairs=int(use.sum()),wins=int(np.sum(mae[use,1]<mae[use,0])),
                mae=[summary(v) for v in mae[use].T],edge=[summary(v) for v in edge[use].T],
                ncc=[summary(v) for v in ncc[use].T])
    return result


def main(out):
    start=monotonic()
    os.umask(0o077)
    out.mkdir(mode=0o700)
    pin(RENDER/"report.json",RENDER_PIN)
    pin(p.PACK/"report.json",p.PACK_SHA)
    pin(Path(p.__file__),PROG)
    for name,value in p.SOURCES.items():
        pin(p.ROOT/name,value)
    budget(out)
    check(len(TRAIN)==204 and len(HELD)==51,"Split")
    fit_all(out,start)
    sealed=out/"proposals.json"
    lock=digest(sealed)
    fit.write(out/"seal.json",dict(sha256=lock))
    print("sealed",lock,flush=True)
    rows=[]
    for row in json.loads(sealed.read_bytes())["anchors"]:
        reads=[]
        result=score(row,p.inputs(row["scene"],1024),reads)
        check(all(k in HELD for k,_ in reads[1:]),"Scoring split")
        result.update(reads=reads)
        rows.append(result)
        print(row["scene"],row["anchor"],result["weak"]["accepted"],result["track_pass"],flush=True)
    budget(out)
    pin(sealed,lock)
    check(monotonic()-start<240,"Deadline")
    fit.write(out/"report.json",dict(status="PASS",script=digest(Path(__file__)),proposals=lock,
              train=TRAIN,reserved=sorted(HELD),results=rows,elapsed=monotonic()-start,
              peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,raw_reads=0,dev_reads=0,final_reads=0,
              scope="Training-only geometry feasibility. Shared maps and baseline used all training views."))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out",type=Path,required=True)
    main(cli.parse_args().out)

