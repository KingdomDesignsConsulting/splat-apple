"""P615. Attribute continuous alpha weights alongside exact byte-rounded P614 RGB."""
import argparse
import json
from pathlib import Path
import os
import resource
import subprocess
from time import monotonic
from hashlib import sha256
import move614 as m
from move614 import p, s, np, fit, check, budget, pin, digest, Image
ref=p.ablate.ref
HISTORY=fit.DATA/"phase614-move-20261215-052705"
PINS={"move614.py":"68680b557ffe04f30c37458356a3725ca3f57c5235edbd314d6938e450de4ff1",
      "trace615.cpp":"edec1a9f55b7eb97eec8511d14b54a14e033574cb3fb5dfcd7964aca1990edb1"}


def project(data, width, height, rotation, eye, lens):
    # Float64 perspective and explicit projected covariance, then round each RGB blend.
    view = (data[:, :3] - eye) @ rotation.T
    selected = (view[:, 2] > .01) & (data[:, 7] >= 1/255)
    q, rows = view[selected], data[selected].astype(float)
    ndc = q[:, :2]/q[:, 2:3]
    uv = ndc*lens[:2]+lens[2:]
    j = (rotation[0]-ndc[:, :1]*rotation[2])*(lens[0]/q[:, 2:3])
    k = (rotation[1]-ndc[:, 1:2]*rotation[2])*(lens[1]/q[:, 2:3])

    def bilinear(a, b):
        return ((a*b*rows[:, 8:11]).sum(1) +
                ((a[:, [0,0,1]]*b[:, [1,2,2]] + b[:, [0,0,1]]*a[:, [1,2,2]])*rows[:, 12:15]).sum(1))

    cov = np.column_stack((bilinear(j,j)+.3, bilinear(j,k), bilinear(k,k)+.3))
    limit = np.minimum(128, 3.33*np.sqrt(cov[:, [0,2]]))
    visible = ((uv+limit >= 0) & (uv-limit <= (width-1,height-1))).all(1)
    idx = np.flatnonzero(visible)
    order = idx[np.argsort(-q[idx, 2], kind="stable")]
    ex, ey = limit[order].T
    a = 4*np.dot(ex, ey)
    b = 2*(ex+ey).sum()
    room = ref.LIMIT - len(order)
    scale = 1. if a+b <= room else 2*room/(b+np.sqrt(b*b+4*a*room))
    packet = np.column_stack((uv[order], cov[order], limit[order]*scale, rows[order, 4:8]))
    return packet,np.flatnonzero(selected)[order]


def trace(exe,packet,n,w,h):
    out=subprocess.run([exe,str(w),str(h),str(n)],input=packet.astype("<f8").tobytes(),
                       stdout=subprocess.PIPE,timeout=60,check=True).stdout
    size=w*h
    check(len(out)==67*size+8*350000,"Payload")
    rgb=np.frombuffer(out,np.uint8,3*size).reshape(h,w,3)
    values=np.frombuffer(out,"<f8",8*size,3*size).reshape(h,w,8)
    mass=np.frombuffer(out,"<f8",350000,67*size)
    check(np.allclose(values[:,:,:4].sum(2),1,atol=1e-11,rtol=0) and
          abs(mass.sum()-(1-values[:,:,0]).sum())<1e-6,"Mass")
    return rgb,values,mass


def smoke(exe):
    rows=np.array([[0,0,1,0,1,1,1,1,0,0,.6,1,1],[0,0,1,0,1,1,1,0,1,0,.5,0,0]])
    for packet,shares in [(rows,[.2,.5,.3,0,.3,0,.5,0]),(rows[::-1],[.2,.2,.6,0,.6,0,.6,1])]:
        _,v,_=trace(exe,packet,1,1,1)
        check(np.allclose(v[0,0],shares),"Order")
    rows[:,10]=[1,.001]
    rgb,v,_=trace(exe,rows,1,1,1)
    check(rgb[0,0,0]==252 and v[0,0,6]==.99,"Cutoff")
    rows[:,10]=[1,.5]
    _,v,_=trace(exe,rows,1,1,1)
    check(v[0,0,6]==.5 and v[0,0,7]==0,"Occlusion")
    for col,value in [(11,1),(10,2),(2,-1),(0,np.nan)]:
        bad=rows.copy()
        bad[1,col]=value
        try:
            trace(exe,bad,1,1,1)
        except subprocess.CalledProcessError:
            continue
        raise RuntimeError("Bad input accepted")


def summarize(x,err):
    t,sp,mid,shell,hist,edge,best,idx=x.T
    mass=(1-t).sum()
    check(mass>0,"No visible coverage")
    return dict(n=len(x),mae=float(err.mean()),coverage=float(1-t.mean()),below95=float((t>.05).mean()),
                sparse=float(sp.sum()/mass),interior=float(mid.sum()/mass),shell=float(shell.sum()/mass),
                moved=float(hist.sum()/mass),edge=float(edge.sum()/mass),top=float(best.sum()/mass),
                edge05=float((edge>=.05).mean()),moved01=float((hist>=.01).mean()))


def case(scene,i,model,stage,exe,old,out):
    grid=p.inputs(scene,1024)
    pose,photo=p.target(grid,i)
    pos=pose.copy()
    top=(len(photo)-576)/2
    pos[15]-=top
    j=int(top)
    target=(1-top+j)*photo[j:j+576].astype(float)+(top-j)*photo[j+1:j+577]
    args=(model,1024,576,pos[:9].reshape(3,3),pos[9:12],pos[12:])
    original,proof=p.ablate.raster(old,*args)
    packet,ids=project(*args)
    moved=np.array([e["row"] for e in stage["moves"]])
    observed,x,mass=trace(exe,np.column_stack((packet,ids,np.isin(ids,moved))),stage["sparse"],1024,576)
    check(np.array_equal(original,observed) and len(ids)==proof["visible"],"RGB mismatch")
    check(abs(mass[moved].sum()-x[:,:,4].sum())<1e-8,"Historical mass")
    gradient=np.hypot(*np.gradient(s.luma(target))).ravel()
    err=np.abs(original-target).mean(2).ravel()
    bins=np.array_split(np.argsort(gradient,kind="stable"),10)
    ranked=[g[np.argsort(err[g],kind="stable")] for g in bins]
    groups=dict(all=np.arange(len(err)),high=np.concatenate([g[-(len(g)//5):] for g in ranked]),
                low=np.concatenate([g[:len(g)//5] for g in ranked]))
    stats={k:summarize(x.reshape(-1,8)[v],err[v]) for k,v in groups.items()}
    base=out/f"{scene}-{i}"
    Image.fromarray(original).save(base.with_suffix(".png"))
    np.savez_compressed(base.with_suffix(".npz"),weights=x[:,:,:7].astype("<f4"),
                        top_id=x[:,:,7].astype("<i4"),mass=mass,error=err.reshape(576,1024).astype("<f4"))
    return dict(scene=scene,camera=i,target=grid[2]["frames"][i],rgb=sha256(original).hexdigest(),
                png=digest(base.with_suffix(".png")),maps=digest(base.with_suffix(".npz")),
                moved=dict(rows=len(moved),projected=len(np.intersect1d(ids,moved)),
                    nonzero=int((mass[moved]>0).sum()),pixel_equivalent=int((mass[moved]>=1).sum()),
                    top=len(np.intersect1d(x[:,:,7],moved))),stats=stats,**proof)


def main(out):
    start=monotonic()
    os.umask(0o077)
    out.mkdir(mode=0o700)
    budget(out)
    for name,value in {**PINS,**p.SOURCES,"progressive.py":s.PROG,"sweep613.py":m.SWEEP}.items():
        pin(p.ROOT/name,value)
    old=p.ablate.compile_checked(out)
    exe=out/"trace"
    subprocess.run(["/usr/bin/clang++","-std=c++17","-O3","-ffp-contract=off",p.ROOT/"trace615.cpp","-o",exe],
                   check=True,timeout=60)
    smoke(exe)
    history="5e5985a1ec1da95b5c605a9556544545d74634de1d6511ccf04c5de8ed1c7413"
    report=m.read(HISTORY/"report.json",history)
    stages=m.read(HISTORY/"moves.json",report["seal"])
    rc=m.read(m.RC/"report.json",m.RC_PIN)
    pin(p.PACK/"report.json",p.PACK_SHA)
    results=[]
    for scene,views in s.ANCHORS.items():
        entry,=[x for x in rc["scenes"] if x["scene"]==scene]
        check(entry["binary"]==stages[scene]["parent"],"Parent")
        path=m.RC/(scene+".bin")
        pin(path,entry["binary"])
        model=np.fromfile(path,"<f4").reshape(350000,16)
        p.validate(model)
        for i in views:
            row=case(scene,i,model,stages[scene],exe,old,out)
            results.append(row)
            print(scene,i,row["moved"],flush=True)
            budget(out)
    check(monotonic()-start<180 and sum(f.stat().st_size for f in out.iterdir())<128<<20,"Work limit")
    fit.write(out/"report.json",dict(status="PASS",script=digest(Path(__file__)),sources=PINS,
              exe=digest(exe),old=digest(old),rc=m.RC_PIN,history=history,pack=p.PACK_SHA,
              maps=["transmission","sparse","interior","shell","historical","box_boundary","top_weight"],
              scope="P614 CPU replay. Continuous weights before byte rounding. No candidate application.",
              groups="Highest and lowest MAE fifths per target gradient decile",prepared_reads=4,
              dev_reads=0,final_reads=0,raw_reads=0,results=results,elapsed=monotonic()-start,
              rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out",type=Path,required=True)
    main(cli.parse_args().out)

