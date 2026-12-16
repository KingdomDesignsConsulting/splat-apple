"""CPU training-only edge widths in native photo pixels. No upscaling or gradient enhancement."""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import resource
import shutil
import time

import cv2 as cv
import numpy as np

VIDEO="d443d839dd7158af7d88148103a636254a85fddb9084806696eda7c87ef6eb51"
INITIAL="dcaa16afbeea4939c51eb1a09712593fcf4e8ce617833a69ab7a1174934fe85f"
GRADES=("sharp","soft","blurred","ungraded")
cv.setNumThreads(1)
cv.ocl.setUseOpenCL(False)


def check(ok,msg):
    if not ok:
        raise ValueError(msg)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path,data):
    with path.open("x") as stream:
        json.dump(data,stream,indent=2,sort_keys=True,allow_nan=False)


def widths(profiles,offset):
    # Endpoint means and monotonicity exclude weak, multi-edge and ringing profiles.
    lo=profiles[:,:5].mean(axis=1)
    hi=profiles[:,-5:].mean(axis=1)
    contrast=hi-lo
    backward=np.maximum(-np.diff(profiles,axis=1),0).sum(axis=1)
    normalized=(profiles-lo[:,None])/np.maximum(1,contrast[:,None])
    def crossing(value):
        j=np.argmax(normalized>=value,axis=1).clip(1,len(offset)-1)
        i=np.arange(len(j))
        a,b=normalized[i,j-1],normalized[i,j]
        return offset[j-1]+(offset[j]-offset[j-1])*np.clip((value-a)/np.maximum(1e-6,b-a),0,1)
    start,mid,end=map(crossing,(.1,.5,.9))
    keep=((contrast>=32)&(backward<=.12*contrast+2)&(np.abs(mid)<=3)
          &(start>-14)&(end<14)&(end>start))
    return end-start,keep


def measure(gray):
    check(gray.shape==(2160,3840) and gray.dtype==np.uint8,"Expected native 4K luma")
    # One strongest edge per 40x40 block, normal from smoothed 3x3 Sobel.
    h,w=gray.shape
    sm=cv.GaussianBlur(gray,(3,3),.8)
    x=cv.Sobel(sm,cv.CV_32F,1,0,ksize=3,scale=.125)
    y=cv.Sobel(sm,cv.CV_32F,0,1,ksize=3,scale=.125)
    strength=cv.magnitude(x,y)
    block=strength.reshape(h//40,40,w//40,40).transpose(0,2,1,3)
    k=block.reshape(-1,1600).argmax(1)
    iy,ix=np.divmod(np.arange(len(k)),w//40)
    yy,xx=iy*40+k//40,ix*40+k%40
    ok=(strength[yy,xx]>=2)&(xx>=17)&(xx<w-17)&(yy>=17)&(yy<h-17)
    xx,yy=xx[ok],yy[ok]
    dx=x[yy,xx]/strength[yy,xx]
    dy=y[yy,xx]/strength[yy,xx]
    t=np.arange(-16,16.01,.5,dtype=np.float32)
    if len(xx):
        profiles=cv.remap(gray.astype(np.float32),
            xx.astype(np.float32)[:,None]+dx[:,None]*t,
            yy.astype(np.float32)[:,None]+dy[:,None]*t,cv.INTER_LINEAR)
        spread,valid=widths(profiles,t)
    else:
        spread=np.array([])
        valid=np.array([],dtype=bool)
    theta=np.arctan2(dy[valid],dx[valid])
    orientation=np.floor(theta*(4/np.pi)+.5).astype(int)%4
    spread=spread[valid]
    cells=(yy[valid]//360)*8+xx[valid]//480
    occupied=int(np.sum(np.bincount(cells,minlength=48)>=4))
    qualified=len(spread)>=64 and occupied>=8
    median=float(np.median(spread)) if len(spread) else None
    grade="ungraded" if not qualified else "sharp" if median<=3 else "soft" if median<=5 else "blurred"
    stats=[spread[orientation==i] for i in range(4)]
    medians=[float(np.median(v)) if len(v)>=16 else None for v in stats]
    direction=None
    if qualified and None not in medians:
        direction=bool(max(medians)>5 and max(medians)>=1.8*min(medians))
    return dict(grade=grade,profiles=len(spread),occupied_cells=occupied,
                median_px=median,quartiles=np.percentile(spread,[25,75]).tolist() if len(spread) else [],
                fraction_over_5=float(np.mean(spread>5)) if qualified else None,
                orientation_medians=medians,orientation_counts=list(map(len,stats)),
                directional=direction,candidates=len(xx))


def synthetic():
    # Gaussian steps of known width, over all blocks. Blank images must never qualify.
    marks=[]
    for sigma,expected in [(.65,"sharp"),(1.55,"soft"),(3.2,"blurred")]:
        y=np.zeros((2160,3840),np.uint8)
        y[:,20:]=np.where((np.arange(3820)//40)%2,0,180)
        result=measure(cv.GaussianBlur(y,(0,0),sigma))
        check(result["grade"]==expected and abs(result["median_px"]-2.5631*sigma)<.65,"Synthetic width")
        marks.append(result["median_px"])
    check(measure(np.zeros_like(y))["grade"]=="ungraded","Blank")
    return marks


def summary(rows):
    good=[r for r in rows if r["grade"]!="ungraded"]
    return dict(images=len(rows),qualified=len(good),grades=dict(Counter(r["grade"] for r in rows)),
                quartiles=np.percentile([r["median_px"] for r in good],[25,50,75]).tolist() if good else [],
                directional=sum(r["directional"] is True for r in good),
                directional_measured=sum(r["directional"] is not None for r in good))


def run(a):
    os.umask(0o077)
    start=time.monotonic()
    marks=synthetic()
    print("synthetic",marks,flush=True)
    if a.smoke:
        return
    check(digest(a.manifest)==a.pin,"Manifest SHA")
    data=json.loads(a.manifest.read_bytes())
    check(data["video_sha256"]==VIDEO and data["status"]=="PASS","Training video")
    photos=data["photos"]
    if a.pin==INITIAL:
        check(len(photos)==286,"Initial set")
    a.out.mkdir(mode=0o700)
    rows=[]
    for name,rec in sorted(photos.items()):
        check(Path(name).name==name and name.endswith(".jpg"),"Photo name")
        path=a.images/name
        check(not path.is_symlink() and digest(path)==rec["sha256"],"Photo digest")
        im=cv.imread(str(path),cv.IMREAD_GRAYSCALE|cv.IMREAD_IGNORE_ORIENTATION)
        row=dict(name=name,sha256=rec["sha256"],source_frame=rec["source_frame"],**measure(im))
        rows.append(row)
        if len(rows)%25==0:
            print("processed",len(rows),flush=True)
        check(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss < 3<<30,"RSS cap")
    check(len({r["source_frame"] for r in rows})==len(rows),"Duplicate frame")
    # Round-robin central ranks in each grade. Copy bytes unchanged for private review.
    pool={k:sorted([r for r in rows if r["grade"]==k],
          key=lambda r:(r["median_px"] or 0,r["source_frame"])) for k in GRADES}
    n={k:0 for k in GRADES}
    while sum(n.values())<min(10,len(rows)):
        for k in GRADES:
            if n[k]<len(pool[k]) and sum(n.values())<10:
                n[k]+=1
    samples={}
    folder=a.out/"examples"
    folder.mkdir()
    for k,count in n.items():
        for j in range(count):
            r=pool[k][(2*j+1)*len(pool[k])//(2*count)]
            dst=folder/(k+"-"+r["name"])
            shutil.copyfile(a.images/r["name"],dst)
            check(digest(dst)==r["sha256"],"Example")
            samples[dst.name]=r["sha256"]
    report=dict(status="PASS",script=digest(Path(__file__)),video=VIDEO,manifest=a.pin,
            opencv=cv.__version__,numpy=np.__version__,synthetic=marks,summary=summary(rows),
            photos=rows,examples=samples,elapsed=time.monotonic()-start,
            rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    save(a.out/"report.json",report)
    print(report["summary"])


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--smoke",action="store_true")
    p.add_argument("--manifest",type=Path)
    p.add_argument("--pin")
    p.add_argument("--images",type=Path)
    p.add_argument("--out",type=Path)
    run(p.parse_args())
