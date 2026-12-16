"""Diagnostic motion samples using same nominal Bench trajectory; no occlusion claim."""
import score656 as score
from score656 import np,z,v,s,p,fit,Image,pin,digest,check,W,H
import argparse
from pathlib import Path
import os
import signal

CAMERA="cbfd073016ca963924911f24059eab66a0f98c8890b2d9fbada03b7602672f52"


def pose(poses,i):
    # Approximate Swift float32 reductions using numpy. Projection is used for crop placement only.
    t=np.float32(2*np.pi*i/180)
    approach=np.float32(.5)*(1-np.cos(t))
    angle=np.float32(.24)*np.sin(t)
    result=poses[90].copy()
    right,down,front=result[:9].reshape(3,3).copy()
    eyes=poses[:,9:12]
    center=np.add.accumulate(eyes,axis=0)[-1]/np.float32(255)
    rms=np.sqrt(np.add.accumulate(np.sum((eyes-center)**2,axis=1))[-1]/np.float32(255))
    result[:3]=np.cos(angle)*right-np.sin(angle)*front
    result[6:9]=np.sin(angle)*right+np.cos(angle)*front
    result[9:12]+=np.float32(.16)*rms*np.sin(t)*right
    result[9:12]+=np.float32(.04)*rms*np.sin(2*t)*down
    result[9:12]+=np.float32(.25)*rms*approach*front
    result[14:]-=[319.5,239.5]
    result[12:]*=np.float32(W/640)*(1+.5*approach)
    result[14:]+=[959.5,539.5]
    return result


def main(a):
    signal.alarm(90)
    os.umask(0o077)
    out=a.out
    out.mkdir(mode=0o700)
    pin(Path(score.__file__),"2bd74c2c741fd5d49814f4676f14e332c87c1d1459bd3b812ecf09815e3c7dd9")
    model=z.m.read(score.ROOT/"report.json",score.PIN)
    seal=z.m.read(score.ROOT/"fit.json",model["fit"])
    record=z.m.read(s.RC/"report.json",s.RC_PIN)
    k,=[r for r in record["scenes"] if r["scene"]=="kitchen"]
    sources=[score.receipt(pair,identity,CAMERA) for pair,identity in
             zip((a.parent,a.candidate),(k["binary"],seal["binaries"]["fit"]))]
    for src in sources:
        check(src[1]["motion-0.bgra"]==src[1]["90.bgra"],"Route start")
    prior=z.m.read(v.ROOT/"report.json",v.PROOF)
    file=v.ROOT/"layers-49.npz"
    pin(file,prior["results"][0]["maps"])
    with np.load(file,allow_pickle=False) as data:
        points,labels=data["points"],data["labels"]
    poses=np.array(z.m.read(s.RC/"kitchen.json",CAMERA)["poses"],np.float32)
    rows=[]
    for i in score.MOTION:
        frames=[score.image(src,f"motion-{i}.bgra") for src in sources]
        xy,d=z.s.project(pose(poses,i),points)
        xx,yy=np.rint(xy).astype(int).T
        visible=(d>.01)&(xx>0)&(xx<W-1)&(yy>0)&(yy<H-1)
        colors=[img@score.Y for img in frames]
        stats={}
        for j,name in enumerate(v.NAMES,1):
            selected=visible&(labels==j)
            if not selected.any():
                stats[name]=dict(n=0)
                continue
            flat=np.unique(yy[selected]*W+xx[selected])
            y,x=np.divmod(flat,W)
            diff=np.abs(frames[1][y,x].astype(float)-frames[0][y,x])
            rms=[float(np.sqrt(np.mean((f[y,x+1]-f[y,x-1])**2+(f[y+1,x]-f[y-1,x])**2))) for f in colors]
            stats[name]=dict(n=len(flat),mean_abs=float(diff.mean()),changed=float(np.mean(np.any(diff>0,axis=1))),
                             gradient=rms,center=[int(np.median(x)),int(np.median(y))])
        files={}
        if i==90:
            for region in ("body","bucket","wood_left"):
                if not stats[region]["n"]:
                    continue
                x,y=np.clip(np.asarray(stats[region]["center"])-[240,180],0,[W-480,H-360])
                for arm,img in zip(("parent","fit"),frames):
                    path=out/f"{arm}-{region}.png"
                    Image.fromarray(img[y:y+360,x:x+480]).save(path,compress_level=1)
                    files[path.name]=digest(path)
            for arm,img in zip(("parent","fit"),frames):
                path=out/f"{arm}-approach.png"
                Image.fromarray(img).save(path,compress_level=1)
                files[path.name]=digest(path)
        rows.append(dict(frame=i,stats=stats,files=files))
        print(i,{k:(v["n"],round(v.get("mean_abs",0),3)) for k,v in stats.items()})
    fit.write(out/"report.json",dict(status="PASS",source=digest(Path(__file__)),
              receipts=[a.parent[1],a.candidate[1]],poses=CAMERA,results=rows,
              scope="Diagnostic projected sites only. Visibility and disocclusion unknown, no reference photo."))


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--parent",nargs=2,required=True)
    cli.add_argument("--candidate",nargs=2,required=True)
    cli.add_argument("--out",type=Path,required=True)
    main(cli.parse_args())

