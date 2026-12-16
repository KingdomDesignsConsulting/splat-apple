"""Rank alternate training frames by proxy widths; reserve all acceptances for native measurements."""
import argparse
import json
import os
from pathlib import Path

import edge661 as e
from edge661 import cv,np,check,digest,save

PIN="55377a0ac93a9d6bc6e58a71dc5c7bfb5a01bbd3a226a4e4330403b2e284b7ba"


def proxy(gray):
    # Native proxy luma, no interpolation across frames. Every tile spans 20 proxy pixels.
    h,w=gray.shape
    check((w,h)==(1600,900),"Proxy size")
    sm=cv.GaussianBlur(gray,(3,3),.8)
    dx,dy=(cv.Sobel(sm,cv.CV_32F,i,1-i,ksize=3,scale=.125) for i in (1,0))
    mag=cv.magnitude(dx,dy)
    k=mag.reshape(45,20,80,20).transpose(0,2,1,3).reshape(-1,400).argmax(1)
    yy,xx=np.divmod(np.arange(len(k)),80)
    y,x=yy*20+k//20,xx*20+k%20
    keep=(x>=11)&(x<w-11)&(y>=11)&(y<h-11)&(mag[y,x]>=2)
    if not keep.any():
        return dict(profiles=0,occupied=0,width=None)
    y,x=y[keep],x[keep]
    t=np.arange(-10,10.01,.5,dtype=np.float32)
    nx=dx[y,x]/mag[y,x]
    ny=dy[y,x]/mag[y,x]
    samples=cv.remap(gray.astype(np.float32),
                     x.astype(np.float32)[:,None]+nx[:,None]*t,
                     y.astype(np.float32)[:,None]+ny[:,None]*t,cv.INTER_LINEAR)
    widths,ok=e.widths(samples,t)
    ok &= widths<16
    cells=(y[ok]//150)*8+x[ok]//200
    occupied=int(np.sum(np.bincount(cells,minlength=48)>=4))
    reliable=len(cells)>=64 and occupied>=8
    return dict(profiles=len(cells),occupied=occupied,width=float(np.median(widths[ok])) if reliable else None)


def run(a):
    os.umask(0o077)
    check(digest(Path(e.__file__))==PIN,"Width algorithm")
    check(digest(a.bridge)==a.bridge_pin and digest(a.baseline)==a.baseline_pin,"Receipt identity")
    data=json.loads(a.bridge.read_bytes())
    baseline=json.loads(a.baseline.read_bytes())
    check(data["status"]==baseline["status"]=="PASS" and baseline["script"]==PIN and
          data["video"]==baseline["video"]==e.VIDEO and data["old"]==baseline["manifest"]==e.INITIAL,
          "Train-only identity")
    check(data["evaluation_reads"]==0 and len(data["proxies"])==1143,"Proxy inventory")
    frames={r["source_frame"]:r for r in baseline["photos"]}
    check(len(frames)==len(data["originals"])==286 and all(
          frames[q["source_frame"]]["sha256"]==q["sha256"] for q in data["originals"]),"Original ranks")
    a.out.mkdir(mode=0o700)
    measured={}
    for i,r in enumerate(data["proxies"]):
        path=a.images/r["name"]
        check(r["name"]==f"Proxy_{i:06d}.jpg" and r["source_frame"]==i*5 and
              not path.is_symlink() and digest(path)==r["sha256"],"Unexpected proxy")
        measured[i*5]=dict(**r,**proxy(cv.imread(str(path),cv.IMREAD_GRAYSCALE|cv.IMREAD_IGNORE_ORIENTATION)))
    candidates=[]
    scores=[]
    for k,(idx,q) in enumerate(sorted(frames.items())):
        check(idx//20==k,"Slot mismatch")
        old=measured[idx]
        pool=[measured[j] for j in range(20*k,min(20*k+20,5712),5) if measured[j]["width"] is not None]
        if old["width"] is not None and q["grade"]!="ungraded":
            scores.append([old["width"],q["median_px"]])
        if pool and q["grade"]!="sharp" and old["width"] is not None:
            best=min(pool,key=lambda v:(v["width"],-v["profiles"],v["source_frame"]))
            if best["source_frame"]!=idx and best["width"]<=old["width"]*.9:
                candidates.append(dict(name=q["name"],original_frame=idx,slot=k,grade=q["grade"],source_frame=best["source_frame"],
                    width=best["width"],old_width=old["width"]))
    rho=float(np.corrcoef(np.array(scores).T)[0,1]) if len(scores)>2 else None
    result=dict(status="PASS",script=digest(Path(__file__)),measure=PIN,bridge=a.bridge_pin,
        baseline=a.baseline_pin,video=e.VIDEO,proxy_only=True,native_accepted=0,
        comparable=len(scores),correlation=rho,proposals=candidates,insufficient=[idx for idx in frames if measured[idx]["width"] is None],proxies=list(measured.values()))
    save(a.out/"report.json",result)
    print(len(candidates),len(scores),rho)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for name in ("bridge","baseline","images","out"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--bridge-pin",required=True)
    p.add_argument("--baseline-pin",required=True)
    run(p.parse_args())
