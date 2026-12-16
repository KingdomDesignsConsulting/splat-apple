"""P652. Two fixed P643 crops. P566 training-only surface support, no asset edits."""
import argparse
import json
from pathlib import Path
import os
import signal
import resource
from time import monotonic
import coverage618 as h
from coverage618 import p,t,m,s,c,fit,np,pin,digest,check,budget

CARDS=fit.DATA/"phase643-crops.ube6hV"
CROP_PIN="ed9f59db6000ecc0eda1a1fe89b33b606eeaad7cca2ec9a218ca3776c6479fcc"
SOURCE="196be70266bf7d8dacb1add202d9dd89b05f28c358c4b51fb00b09c1cbf3a51e"
CASES={"room":(168,2),"kitchen":(90,1)}
GRID=1/np.geomspace(1/0.15,1/6.5,161)


def region(scene,x,y):
    if scene=="room":
        return (x>=40)&(x<=149)&(y>=6)&(y<=79)
    return (y>=6)&(y<=92)&(np.abs(x-119-.40*y)<=14)


def select(scene,i,geom):
    xyz,poses,tracks,counts=geom
    anchor=poses[i]
    ids=tracks[i]
    uv,z=s.project(anchor,xyz[ids])
    ids=ids[(z>.04)&(uv>=-64).all(1)&(uv<224).all(1)&(counts[ids]>=3)]
    xy=np.array([[64,24],[132,36],[128,76],[112,60]])
    probes=s.points(anchor,np.tile(xy,(4,1)),np.repeat([.5,1.,2.,4.],4))
    rank=[]
    for j in s.TRAIN:
        shift=np.linalg.norm(poses[j,9:12]-anchor[9:12])
        if j==i or shift<.012 or poses[j,6:9]@anchor[6:9]<.5:
            continue
        q,d=s.project(poses[j],probes)
        inside=(d>.04)&(q>=4).all(1)&(q<[1020,572]).all(1)
        shared=len(np.intersect1d(tracks[j],ids))
        rank.append((-int(inside.sum())-min(16,shared),shift,j))
    picks=[v[-1] for v in sorted(rank)[:12]]
    check(len(picks)==12,"Camera availability")
    return picks[::3],sorted(set(picks)-set(picks[::3]))


def prior(geom,j,xy):
    xyz,poses,tracks,counts=geom
    ids=tracks[j]
    uv,z=s.project(poses[j],xyz[ids])
    ok=(counts[ids]>=3)&(z>.04)&(uv>=0).all(1)&(uv<[1024,576]).all(1)
    check(ok.sum()>=3,"No track prior")
    d,k=s.cKDTree(uv[ok]).query(xy,k=3)
    depths=z[ok][k]
    mid=np.median(depths,axis=1)
    stable=(d[:,2]<=48)&(np.ptp(depths,axis=1)<=.10*mid)
    return mid,stable,d[:,2]


def fit_case(scene,card,trace,out):
    i,tag=CASES[scene]
    check(i in s.TRAIN and card["window"]==[0,0,160,160],"Wrong crop")
    file=CARDS/f"{scene.title()}-{tag}.png"
    pin(file,card["image"])
    geom=h.geometry(scene)
    challenge,fit_ids=select(scene,i,geom)
    poses=geom[1]
    args,rgb,identity=c.frame(scene,i)
    check(identity==trace["target"],"Training identity")
    card_pixels=np.asarray(c.Image.open(file))[32:352:2,0:320:2]
    check(np.array_equal(card_pixels,np.rint(rgb[:160,:160]).astype(np.uint8)),"Crop alignment")
    base=s.luma(rgb)
    path=c.BASE/f"{scene}-{i}.npz"
    pin(path,trace["maps"])
    with np.load(path,allow_pickle=False) as f:
        weights=f["weights"][:160,:160]
        top=f["top_id"][:160,:160]
        error=f["error"][:160,:160]
    y,x=np.mgrid[6:158:4,6:158:4]
    use=region(scene,x,y)
    x,y=x[use],y[use]
    xy=np.column_stack((x,y))
    texture=np.std(np.stack([base[y+dy,x+dx] for dx,dy in s.OFFSETS]),axis=0)
    seed,stable,radius=prior(geom,i,xy)
    depths=np.broadcast_to(GRID,(len(xy),len(GRID)))
    views=[]
    for j in fit_ids:
        photo=s.luma(c.frame(scene,j)[1])
        parts=[s.patches(poses[i],poses[j],base,photo,xy[k:k+48],depths[k:k+48])[:3]
               for k in range(0,len(xy),48)]
        views.append([np.concatenate(v) for v in zip(*parts)])
    valid,ncc,mae=[np.stack(v) for v in zip(*views)]
    loss=np.where(valid,1-ncc+mae/100,10.)
    best=np.sort(loss,axis=0)[:3].mean(0)
    mode=np.argmin(best,axis=1)
    idx=np.arange(len(xy))
    gap=np.where(np.abs(np.arange(len(GRID))-mode[:,None])>4,best,20.).min(1)-best[idx,mode]
    d=GRID[mode]
    points=s.points(poses[i],xy,d)
    matches=valid[:,idx,mode]&(ncc[:,idx,mode]>=.70)&(mae[:,idx,mode]<=20)&(np.abs(loss.argmin(2)-mode)<=2)
    blocked=np.zeros_like(matches)
    corroborated=np.zeros_like(matches)
    for k,j in enumerate(fit_ids):
        q,z=s.project(poses[j],points)
        med,ok,_=prior(geom,j,q)
        blocked[k]=ok&(med<.90*z)
        corroborated[k]=ok&(np.abs(med-z)<=.08*z)&matches[k]
    votes=(matches&~blocked).sum(0)
    evidence=corroborated.sum(0)
    mask=np.ones(len(xy),bool)
    gates={}
    for name,gate in [("textured",texture>=4),("interior",(mode>0)&(mode<160)),
                      ("unique",gap>=.01),("votes",votes>=3),("corroborated",(evidence>=1)|(votes>=4)),
                      ("anchor_clear",~stable|(seed>=.90*d))]:
        mask&=gate
        gates[name]=int(mask.sum())
    rc=m.read(m.RC/"report.json",m.RC_PIN)
    entry,=[v for v in rc["scenes"] if v["scene"]==scene]
    model=m.RC/(scene+".bin")
    pin(model,entry["binary"])
    a=np.fromfile(model,"<f4").reshape(350000,16)
    _,row_depth=s.project(poses[i],a[np.maximum(0,top[y,x]),:3])
    rows=top[y,x]
    roi=region(scene,*np.indices((160,160))[::-1])
    full=weights[roi]
    pixels=top[roi]
    roi_info=dict(count=len(full),mae=float(error[roi].mean()),coverage=float(1-full[:,0].mean()),
                  below95=int((full[:,0]>.05).sum()),shell25=int((full[:,3]>=.25).sum()),
                  shell_mass=float(full[:,3].sum()),top_shell=int((pixels>=330000).sum()),
                  sparse_top=int(((pixels>=0)&(pixels<len(geom[0]))).sum()))
    payload=dict(xy=xy,seed=seed,stable=stable,radius=radius,depth=d,accepted=mask,votes=votes,
                 evidence=evidence,blocked=blocked,texture=texture,gap=gap,top=rows,
                 top_depth=row_depth,weights=weights[y,x],err=error[y,x])
    file=out/(scene+".npz")
    np.savez_compressed(file,**payload)
    return dict(scene=scene,anchor=i,fit=fit_ids,challenge=challenge,roi=roi_info,n=len(xy),
                track_prior=int(stable.sum()),gates=gates,sites=digest(file),target=identity,
                occlusion_flags=int((blocked&valid[:,idx,mode]).sum()),visible_pairs=int(valid[:,idx,mode].sum()),
                front=int((mask&(rows>=0)&(row_depth<.90*d)).sum()),
                behind=int((mask&(rows>=0)&(row_depth>1.10*d)).sum()))


def assess(row,out):
    scene,i=row["scene"],row["anchor"]
    path=out/(scene+".npz")
    pin(path,row["sites"])
    with np.load(path,allow_pickle=False) as data:
        xy,d,seed,stable,accepted=[data[k] for k in ("xy","depth","seed","stable","accepted")]
    poses=h.geometry(scene)[1]
    base=s.luma(c.frame(scene,i)[1])
    challenge=[]
    depth=np.column_stack((d,seed,d*.8,d*1.2))
    for j in row["challenge"]:
        check(j in s.TRAIN and j!=i and j not in row["fit"],"Reused witness")
        photo=s.luma(c.frame(scene,j)[1])
        valid,ncc,mae,_=s.patches(poses[i],poses[j],base,photo,xy,depth)
        challenge.append((valid,ncc,mae))
    valid,ncc,mae=[np.stack(v) for v in zip(*challenge)]
    strong=valid[:,:,0]&(ncc[:,:,0]>=.70)&(mae[:,:,0]<=20)
    confirmed=accepted&(strong.sum(0)>=2)
    tiles=len(np.unique(xy[confirmed]//16,axis=0))
    paired={}
    for j,label in enumerate(["track","near","far"],start=1):
        good=accepted&valid[:,:,0]&valid[:,:,j]
        if j==1:
            good&=stable
        a,b=mae[:,:,0][good],mae[:,:,j][good]
        paired[label]=dict(count=len(a),mae=[float(a.mean()),float(b.mean())] if len(a) else None,wins=int((a<b).sum()))
    good=valid[:,:,0]&accepted
    file=out/(scene+"-challenge.npz")
    np.savez_compressed(file,valid=valid,ncc=ncc,mae=mae,confirmed=confirmed)
    checks=dict(spatial=tiles>=3,confirmed=int(confirmed.sum())>=12,
                agreement=int((strong&good).sum())>=.5*max(1,int(good.sum())),
                controls=all(paired[k]["count"]>=12 and paired[k]["mae"][0]<paired[k]["mae"][1] for k in ("near","far")))
    return dict(scene=scene,valid=int(good.sum()),outside_or_short=int(accepted.sum()*4-good.sum()),
                agreement=int((strong&good).sum()),confirmed=int(confirmed.sum()),tiles=tiles,
                paired=paired,checks=checks,eligible=all(checks.values()),witness=digest(file))


def main(out):
    signal.alarm(180)
    start=monotonic()
    os.umask(0o077)
    out.mkdir(mode=0o700)
    budget(out)
    pin(p.ROOT/"coverage618.py",SOURCE)
    trace=h.verify()
    cards=m.read(CARDS/"report.json",CROP_PIN)
    pin(CARDS/"review_crops.py",cards["source"])
    fits=[]
    for scene,(i,tag) in CASES.items():
        card,=[v for v in cards["rows"] if v["scene"]==scene and v["anchor"]==tag]
        row,=[v for v in trace["results"] if v["scene"]==scene and v["camera"]==i]
        fits.append(fit_case(scene,card,row,out))
        budget(out)
    path=out/"fit.json"
    fit.write(path,fits)
    seal=digest(path)
    fit.write(out/"seal.json",dict(sha256=seal))
    tests=[assess(v,out) for v in fits]
    pin(path,seal)
    budget(out)
    check(sum(f.stat().st_size for f in out.iterdir())<128<<20,"Output limit")
    print(fits,tests,flush=True)
    fit.write(out/"report.json",dict(status="PASS",script=digest(Path(__file__)),cards=CROP_PIN,
              trace=c.TRACE,rc=m.RC_PIN,pack=p.PACK_SHA,seal=seal,results=tests,
              elapsed=monotonic()-start,rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
              raw_reads=0,prepared_reads=28,dev_reads=0,final_reads=0,
              scope="Selected training crops. Challenge photos disjoint from depth fit. Shared calibration."))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out",required=True,type=Path)
    main(cli.parse_args().out)

