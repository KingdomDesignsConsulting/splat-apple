"""P618. Camera-visible track support for P615 coverage diagnostics, no new image reads."""
from pathlib import Path
import argparse
import os
import signal
import resource
from time import monotonic
import color617 as c
from color617 import np,t,m,s,p,fit,pin,digest,check,budget

SOURCE="a81cd9266e11c3a7e217a97277589d3cae24c2df3d7135285610b4afe81c5fd3"


def verify():
    for name,value in {**p.SOURCES,**t.PINS,"trace615.py":c.OBSERVER,"progressive.py":s.PROG,
                       "sweep613.py":m.SWEEP,"color617.py":SOURCE}.items():
        pin(p.ROOT/name,value)
    control=m.read(c.BASE/"report.json",c.TRACE)
    pin(c.BASE/"cpu",control["old"])
    pin(c.BASE/"trace",control["exe"])
    pin(p.PACK/"report.json",p.PACK_SHA)
    return control


def geometry(scene):
    xyz,_,poses,tracks,_=fit.load(scene,False)
    level=p.json.loads((p.PACK/"report.json").read_bytes())["scenes"][scene]["levels"]["1024"]
    path=p.PACK/f"{scene}-1024.npy"
    pin(path,level["poses"])
    view=np.load(path,allow_pickle=False)
    check(np.array_equal(view[:,:12],poses[:,:12]),"Camera frame")
    view[:,15]-=(level["size"][1]-576)/2
    observed=[np.unique(tracks[i]) if i in s.TRAIN else np.empty(0,dtype=int) for i in range(255)]
    counts=np.bincount(np.concatenate(observed),minlength=len(xyz))
    return xyz,view,observed,counts


def support(geom,i,query):
    xyz,view,observed,counts=geom
    ids=observed[i]
    ids=ids[counts[ids]>=3]
    uv,z=s.project(view[i],xyz[ids])
    keep=(z>.04)&(np.linalg.norm(xyz[ids],axis=1)<5.9)&(uv>=0).all(1)&(uv<[1024,576]).all(1)
    check(keep.sum()>=3,"Insufficient tracks")
    d,k=s.cKDTree(uv[keep]).query(query,k=3)
    depths=z[keep][k]
    median=np.median(depths,axis=1)
    stable=(d[:,2]<=48)&(np.ptp(depths,axis=1)<=.08*median)
    return stable,median,int(keep.sum())


def case(row,geom):
    scene,i=row["scene"],row["camera"]
    path=c.BASE/f"{scene}-{i}.npz"
    pin(path,row["maps"])
    with np.load(path,allow_pickle=False) as maps:
        w=maps["weights"]
        err=maps["error"]
        top=maps["top_id"]
    check(i in s.TRAIN and w.shape==(576,1024,7),"Fit control")
    query=np.indices(err.shape).reshape(2,-1)[::-1].T
    stable,depth,n=support(geom,i,query)
    stable=stable.reshape(err.shape)
    interior=(top>=len(geom[0]))&(top<c.SHELL)
    masks={"shell":w[:,:,3]>=.25,"thin":w[:,:,0]>.05}
    masks["gap"]=masks["shell"]|masks["thin"]
    masks["other"]=~masks["gap"]
    groups={}
    for label,mask in masks.items():
        stats={}
        for tag,keep in (("stable",mask&stable),("unsupported",mask&~stable)):
            stats[tag]=dict(n=int(keep.sum()),mae=float(err[keep].mean()) if keep.any() else None,
                            interior_mass=float(w[:,:,2][keep].sum()),top=int(interior[keep].sum()))
        groups[label]=stats
    return dict(scene=scene,camera=i,registered=n,groups=groups)


def main(out):
    signal.alarm(180)
    start=monotonic()
    os.umask(0o077)
    out.mkdir(mode=0o700)
    budget(out)
    control=verify()
    results=[]
    for scene in s.ANCHORS:
        geom=geometry(scene)
        for row in control["results"]:
            if row["scene"]==scene:
                item=case(row,geom)
                results.append(item)
                print(scene,item["camera"],item["groups"]["gap"],flush=True)
                budget(out)
    check(len(results)==4,"Anchor count")
    fit.write(out/"report.json",dict(status="PASS",trace=c.TRACE,script=digest(Path(__file__)),
              results=results,prepared_reads=0,raw_reads=0,dev_reads=0,final_reads=0,
              elapsed=monotonic()-start,rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
              scope="Three observed tracks within 48px with depth range <=8% of median. Proximity only."))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out",type=Path,required=True)
    main(cli.parse_args().out)

