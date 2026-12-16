"""Phase 653. CPU P611 allocation arm. No model or compositor edits."""
import argparse
import math
import os
from pathlib import Path
import resource
import signal
from time import monotonic
import spot652 as z
from HD import rim611 as rim
from HD.rim611 import W,H,s,np,check,pin,digest,Image,p,fit
from scaling import budget

BASE=fit.DATA/"phase611-rim-20261215-024624"
HIST="560a7b6b06ef53124300f48bc7442c022ff50d05c0623b18b4765f1d28e2030a"
PLAN=fit.DATA/"phase625-plan-20261216-011815"
SPLIT="2a267e7244ba0472882bf1fa317d958ff444707b16c49333f6e41571d90113cc"
CONTROL={"room":[152,242],"kitchen":[62,122]}


def allocate(a,cam):
    uv,cov,rgba=s.projected(a,cam)
    depth=((a[:,:3]-cam[9:12])@cam[:9].reshape(3,3).T)[:,2]
    ids=np.flatnonzero((depth>.01)&(a[:,7]>=1/255))
    ids=ids[np.argsort(-depth[ids],kind="stable")]
    check(np.array_equal(a[ids,4:8],rgba),"Projection order")
    baseline=s.allocate("clipped",uv,cov,rgba)
    sigma=np.sqrt(cov[:,[0,2]])
    extent=np.minimum(128,3.33*sigma)
    radius=np.sqrt(np.maximum(0,2*np.log(255*rgba[:,3:4])))
    extent=np.minimum(extent,(radius+.0001)*sigma+.015625)
    keep=((uv+extent>=0)&(uv-extent<=(W-1,H-1))).all(1)
    uv,cov,extent,rgba,ids=(x[keep] for x in (uv,cov,extent,rgba,ids))
    check(np.array_equal(np.column_stack((uv,cov,extent*baseline[2],rgba)),baseline[0]),"Footprint")
    blend=np.clip((4*extent.prod(1)-144)/432,0,1)
    factor=1-.10*(ids>=330000)*blend**2*(3-2*blend)
    extent=extent*factor[:,None]

    def bound(scale):
        lo=np.maximum(0,uv-scale*extent)
        hi=np.minimum((W-1,H-1),uv+scale*extent)
        return np.maximum(1,1+hi-lo).prod(1).sum()
    lo,hi=0.,1.
    for _ in range(18):
        mid=(lo+hi)/2
        if bound(mid)<=s.LIMIT:
            lo=mid
        else:
            hi=mid
    area=math.ceil(bound(lo))
    check(lo>=baseline[2] and area<=s.LIMIT,"Budget")
    packet=np.column_stack((uv,cov,extent*lo,rgba))
    check(np.array_equal(packet[:,:5],baseline[0][:,:5]) and
          np.array_equal(packet[:,7:],baseline[0][:,7:]),"Modified packets")
    return baseline,(packet,area,lo),int((factor<1).sum())


def local(scene,image,raw):
    top=(len(raw)-576)/2
    j=int(top)
    target=(1-top+j)*raw[j:j+160,:160].astype(float)+(top-j)*raw[j+1:j+161,:160]
    frame=np.asarray(image.resize((1024,576),Image.Resampling.LANCZOS))[:160,:160]
    mask=z.region(scene,*np.indices((160,160))[::-1])
    residual=frame-target
    y=residual@np.array([.2126,.7152,.0722])
    dy=np.diff(y,axis=0)[mask[:-1]&mask[1:]]
    dx=np.diff(y,axis=1)[mask[:,:-1]&mask[:,1:]]
    return dict(n=int(mask.sum()),mae=float(np.abs(residual[mask]).mean()),
                edge=math.sqrt((np.mean(dy**2)+np.mean(dx**2))/2))


def case(scene,i,a,grid,old,out):
    pose,raw=p.target(grid,i)
    cam=pose.copy()
    cam[12:14]*=W/1024
    cam[14:]=(cam[14:]+.5-[512,len(raw)/2])*(W/1024)+[W/2-.5,H/2-.5]
    base,candidate,count=allocate(a,cam)
    arms=[]
    for label,info in (("clipped",base),("penalty",candidate)):
        image,proof=rim.render(BASE/"smooth","clipped",info)
        score=s.score(image,raw)
        path=out/f"{scene}-{i}-{label}.png"
        with path.open("xb") as f:
            image.save(f,format="PNG",compress_level=1)
        code=digest(path)
        if i not in CONTROL[scene] and label=="clipped":
            historical,=[r for r in old if (r["scene"],r["view"],r["arm"])==(scene,i,label)]
            check(code==historical["png"] and all(historical[k]==v for k,v in {**score,**proof}.items()),
                  "Historical replay")
        arms.append(dict(label=label,png=code,local=local(scene,image,raw) if i==z.CASES[scene][0] else None,
                         **score,**proof))
    a,b=arms
    gates=dict(psnr=b["psnr"]>=a["psnr"]-.01,ssim=b["ssim"]>=a["ssim"]-.0002)
    if a["local"]:
        gates.update(local=b["local"]["mae"]<=.98*a["local"]["mae"],edge=b["local"]["edge"]<=a["local"]["edge"])
    print(scene,i,gates,b["psnr"]-a["psnr"],b["ssim"]-a["ssim"],a["local"],b["local"],flush=True)
    return dict(scene=scene,camera=i,penalized=count,arms=arms,gates=gates,passed=all(gates.values()))


def main(out):
    signal.alarm(180)
    start=monotonic()
    os.umask(0o077)
    out.mkdir(mode=0o700)
    budget(out)
    pin(Path(z.__file__),"426eded7bd46ca39e3d91b926ef8a5eb7aabb49ca50880c553cc06eb263aa459")
    pin(p.ROOT/"coverage618.py",z.SOURCE)
    pin(Path(rim.__file__),"4ed71f27115d4c4796737d031761d5ce15ac3907e0ff5df9a82f67712212ca58")
    z.h.verify()
    old=z.m.read(BASE/"report.json",HIST)
    pin(BASE/"smooth",old["binary"])
    split=z.m.read(PLAN/"plan.json",SPLIT)
    rc=z.m.read(s.RC/"report.json",s.RC_PIN)
    records=[]
    for entry in rc["scenes"]:
        scene=entry["scene"]
        cfg=split["scenes"][scene]
        excluded=set(cfg["excluded"]+cfg["exclude619"]+sum(cfg["groups"],[]))
        check(set(CONTROL[scene])<=z.s.HELD-excluded,"Control overlap")
        path=s.RC/(scene+".bin")
        pin(path,entry["binary"])
        a=np.fromfile(path,"<f4").reshape(350000,16)
        p.validate(a)
        grid=p.inputs(scene,1024)
        for i in [*s.ref.INPUTS[scene][3],*CONTROL[scene]]:
            records.append(case(scene,i,a,grid,old["records"],out))
            budget(out)
    check(len(records)==8 and sum(f.stat().st_size for f in out.iterdir())<128<<20,"Limit")
    fit.write(out/"report.json",dict(status="PASS",script=digest(Path(__file__)),rc=s.RC_PIN,
              pack=p.PACK_SHA,historical=HIST,split=SPLIT,results=records,
              disposition="CONTINUE" if all(r["passed"] for r in records) else "REJECT",
              elapsed=monotonic()-start,rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
              prepared_reads=8,raw_reads=0,dev_reads=0,final_reads=0,
              scope="CPU P611 diagnostic only. Training anchors and training controls."))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out",required=True,type=Path)
    main(cli.parse_args().out)

