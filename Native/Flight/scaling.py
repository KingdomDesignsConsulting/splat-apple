"""CPU-only 1080p allocation audit. Reuse RC1 rows and four known training anchors."""
import argparse
from hashlib import sha256
from io import BytesIO
import json
import math
import os
from pathlib import Path
import resource
import subprocess
import sys

import progressive as p
import numpy as np
from PIL import Image
from targets566 import ARCHIVES, fit, pin, budget, check, digest
from ablate import ref

RC = fit.DATA/"phase571-selected-20261214-223506"
RC_PIN = "e9ed6a5335a8b43dea111ab428e59bf4088e6761eec4b160f34b65aef5ace6f8"
PROG = "2e160845595349c4d5de67ceff20a38157a427e2488d8426b879f454430fe8cd"
W,H = 1920,1080
LIMIT = 48_000_000


def build(out):
    src = (p.ROOT/"cpu.cpp").read_text()
    for key,value in [("w > 1280 || h <= 0 || h > 720","w > 1920 || h <= 0 || h > 1080"),
                      ("if (std::fwrite(image", 'std::fprintf(stderr,"%lld\\n",boxes);\n    if (std::fwrite(image')]:
        check(src.count(key)==1,"Compositor drift")
        src = src.replace(key,value)
    file = out/"audit.cpp"
    with file.open("x") as f:
        f.write(src)
    exe = out/"audit"
    subprocess.run(["/usr/bin/clang++","-std=c++17","-O3","-ffp-contract=off",file,"-o",exe],check=True,timeout=60)
    control = ref.fixture()
    observed,_ = p.ablate.raster(exe,control,*ref.SIZE,np.eye(3),np.zeros(3),ref.LENS)
    check(np.array_equal(observed,ref.render(control)[0]), "Synthetic oracle mismatch")
    return exe


def projected(data,pose):
    # Same pinhole and EWA footprint as the CPU oracle, float64 projection.
    r = pose[:9].reshape(3,3)
    view = (data[:,:3]-pose[9:12]) @ r.T
    idx = np.flatnonzero((view[:,2]>.01)&(data[:,7]>=1/255))
    idx = idx[np.argsort(-view[idx,2],kind="stable")]
    q,rows = view[idx],data[idx].astype(float)
    ndc = q[:,:2]/q[:,2:3]
    uv = ndc*pose[12:14]+pose[14:]
    j = (r[0]-ndc[:,:1]*r[2])*(pose[12]/q[:,2:3])
    k = (r[1]-ndc[:,1:2]*r[2])*(pose[13]/q[:,2:3])
    def form(a,b):
        return ((a*b*rows[:,8:11]).sum(1) +
                ((a[:,[0,0,1]]*b[:,[1,2,2]]+b[:,[0,0,1]]*a[:,[1,2,2]])*rows[:,12:15]).sum(1))
    cov = np.column_stack((form(j,j)+.3,form(j,k),form(k,k)+.3))
    return uv,cov,rows[:,4:8]


def allocate(variant,uv,cov,rgba):
    sigma = np.sqrt(cov[:,[0,2]])
    extent = np.minimum(128,3.33*sigma)
    if variant!="uniform":
        radius = np.sqrt(np.maximum(0,2*np.log(255*rgba[:,3:4])))
        extent = np.minimum(extent,(radius+.0001)*sigma+.015625)
    if variant=="detail":
        area = extent.prod(1,keepdims=True)
        extent *= (rgba[:,3:4]/(1+area/1024))**.125
    ok = ((uv+extent>=0)&(uv-extent<=(W-1,H-1))).all(1)
    uv,cov,extent,rgba = (x[ok] for x in (uv,cov,extent,rgba))
    ex,ey = extent.T
    a,b,room = 4*np.dot(ex,ey),2*(ex+ey).sum(),LIMIT-len(uv)
    scale = 1. if a+b<=room else 2*room/(b+np.sqrt(b*b+4*a*room))
    if variant=="clipped":
        # Credit only the continuous area outside the screen, keep +1 on each axis.
        def bound(s):
            low = np.maximum(0,uv-s*extent)
            high = np.minimum((W-1,H-1),uv+s*extent)
            return np.maximum(1,1+high-low).prod(1).sum()
        lo,hi = 0.,1.
        for _ in range(18):
            mid = (lo+hi)/2
            if bound(mid)<=LIMIT:
                lo = mid
            else:
                hi = mid
        scale = lo
        area = math.ceil(bound(scale))
    else:
        scale = float(np.nextafter(np.float32(scale),np.float32(0)))
        area = math.ceil((a*scale+b)*scale)+len(uv)
    check(0<area<=LIMIT and 0<scale<=1 and np.isfinite(extent).all(),"Budget")
    return np.column_stack((uv,cov,extent*scale,rgba)),area,scale


def draw(exe,variant,projection):
    packet,area,scale = allocate(variant,*projection)
    result = subprocess.run([exe,str(W),str(H)],input=packet.astype("<f8").tobytes(),capture_output=True,
                            timeout=60,check=True)
    boxes = int(result.stderr)
    check(0<boxes<=area<=LIMIT and len(result.stdout)==W*H*7,"Work cap")
    rgb = np.frombuffer(result.stdout,np.uint8,count=W*H*3).reshape(H,W,3)
    alpha = np.frombuffer(result.stdout,"<f4",offset=W*H*3)
    return Image.fromarray(rgb),dict(area_bound=area,actual_boxes=boxes,scale=scale,visible=len(packet),
                       coverage=float(alpha.mean()),opaque_half=float(np.mean(alpha>=.5)),
                       uncovered=float(np.mean(alpha==0)))


def native(scene,i,prepared):
    root,staged,size = ARCHIVES[scene]
    path = fit.DATA/root/"staged.json"
    pin(path,staged)
    rows = json.loads(path.read_bytes())["training_views"]
    check(i in ref.INPUTS[scene][3] and len(rows)==255,"Training anchors only")
    name = rows[i]["name"]
    check(name==Path(name).name and name.endswith(".JPG"),"Invalid training name")
    file = path.parent/"train_images"/name
    check(file.is_file() and not file.is_symlink() and not file.parent.is_symlink() and
          file.stat().st_size<=16<<20,"Training file")
    blob = file.read_bytes()
    check(sha256(blob).hexdigest()==rows[i]["sha256"],"Training JPEG identity")
    with Image.open(BytesIO(blob),formats=["JPEG"]) as photo:
        check(photo.size==size,"Dimensions")
        rgb = photo.convert("RGB")
    check(rgb.resize((1024,len(prepared)),Image.Resampling.LANCZOS).tobytes()==prepared.tobytes(),"Training crosswalk")
    # Kitchen has a 4:3 calibrated grid but a 3:2 sensor. A 1536-wide
    # grid would interpolate extra vertical samples beyond the native 1039.
    grid = (1536,1024) if scene=="room" else (1376,1032)
    check(all(a<=b for a,b in zip(grid,size)), "No native upsampling")
    return np.asarray(rgb.resize(grid,Image.Resampling.LANCZOS))


def score(frame,photo):
    ph,w = photo.shape[:2]
    h = w*9//16
    t = (ph-h)/2
    j = int(t)
    target = (1-t+j)*photo[j:j+h].astype(float)+(t-j)*photo[j+1:j+1+h]
    small = np.asarray(frame.resize((w,h),Image.Resampling.LANCZOS))
    metrics = ref.metrics(small,target)
    y = ((small-target)/255) @ np.array([.2126,.7152,.0722])
    edge = math.sqrt((np.mean(np.diff(y,axis=0)**2)+np.mean(np.diff(y,axis=1)**2))/2)
    return dict(width=w,height=h,top=t,edge=edge,target=sha256(photo).hexdigest(),
                psnr=metrics["psnr"],ssim=metrics["ssim"],mae=metrics["mae"])


def main(args):
    os.umask(0o077)
    out=args.out
    out.mkdir(mode=0o700)
    budget(out)
    pin(RC/"report.json",RC_PIN)
    pin(p.PACK/"report.json",p.PACK_SHA)
    pin(Path(p.__file__),PROG)
    for name,value in p.SOURCES.items():
        pin(p.ROOT/name,value)
    report = json.loads((RC/"report.json").read_bytes())
    check(report["status"]=="PASS" and report["pack"]==p.PACK_SHA,"RC1 lineage")
    exe=build(out)
    records=[]
    arms = ("uniform","opacity") if args.group=="first" else ("detail","clipped")
    for entry in report["scenes"]:
        scene=entry["scene"]
        file=RC/(scene+".bin")
        pin(file,entry["binary"])
        pin(RC/(scene+".json"),entry["cameras"])
        model=np.fromfile(file,"<f4").reshape(-1,16)
        p.validate(model)
        poses = np.array(json.loads((RC/(scene+".json")).read_bytes())["poses"])
        grid=p.inputs(scene,1024)
        for i in ref.INPUTS[scene][3]:
            pose,target=p.target(grid,i)
            check(np.array_equal(poses[i,:12],pose[:12]),"Registration")
            targets=[target]
            if args.native:
                targets.append(native(scene,i,target))
            cam=pose.copy()
            cam[12:14]*=W/1024
            cam[14:]=(cam[14:]+.5-[512,len(target)/2])*(W/1024)+[W/2-.5,H/2-.5]
            projection=projected(model,cam)
            for variant in arms:
                image,proof=draw(exe,variant,projection)
                file=out/f"{scene}-{i}-{variant}.png"
                with file.open("xb") as f:
                    image.save(f,format="PNG",compress_level=1)
                scores=[score(image,v) for v in targets]
                records.append(dict(scene=scene,view=i,variant=variant,png=digest(file),scores=scores,**proof))
                print(scene,i,variant,[(s["psnr"],s["ssim"],s["edge"]) for s in scores],proof,flush=True)
    budget(out)
    check(sum(p.stat().st_size for p in out.iterdir())<128<<20 and len(records)==8,"Output cap")
    fit.write(out/"report.json",dict(status="PASS",source=digest(Path(__file__)),cpu=digest(out/"audit.cpp"),
              binary=digest(exe),original=p.SOURCES,progressive=PROG,rc=RC_PIN,targets=p.PACK_SHA,
              records=records,native_reads=4 if args.native else 0,prepared_reads=4,dev_reads=0,final_reads=0,
              rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group",choices=["first","second"],required=True)
    parser.add_argument("--native",action="store_true")
    parser.add_argument("--out",type=Path,required=True)
    main(parser.parse_args())

