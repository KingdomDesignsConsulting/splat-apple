"""Matched, bounded continuation of the 350k Flight trainer using the P566 training set."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
from time import monotonic

import targets566 as source
from targets566 import pin, check, fit, digest, budget
import ablate
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent
PACK = fit.DATA/"phase566-targets-20261214-222327"
PACK_SHA = "52d818623b6a17e8a2df02678296136b78f80164b7d136374460ecc657bdb77b"
SOURCES = {
    "targets566.py":"ffff1794c4b2177d93f2372a43220cae1a111f71120baf8b3d993b5fde77f82e",
    "learn.cpp":"216474e8cc7cdb65a5ab364c92c3adeb5d05a1fe0ed9a61a6a7398779c0652e5",
    "fit.py":"7a4280f54bbcf5ec0760a1a0c0fa757130516397cb5c2a2316a3f9a22e97c3f0",
    "cpu.cpp":"2732c053aed791f4685b090c8c9f26fc89656ea780c2d2361b5d5ebdef8f5326",
    "reference.py":"1f5634a869d40e98ce3f24dd0b146046a590f7d373e8e76401f0d4e5f9e7f019",
    "diagnose.py":"3b8796f7e11fe7ed1ca20b52757999ddfc22f5d885cc94dc97972b810a2a20ac",
    "ablate.py":"d128f303e829390fdd31105cd5cb2495f2ffa968659c6aabb7e76c13900eb38d",
}


def learner(out):
    # Same arithmetic. Allow the calibrated dimensions, record each interaction count.
    code = (ROOT/"learn.cpp").read_text()
    for old,new in [
            ("w>640 || height<1 || height>480","w>1024 || height<1 || height>768"),
            ("    int start=0;",'    std::fprintf(stderr,"%zu\\n",rays.size());\n    int start=0;'),
            ("            rays.push_back", "            if(rays.size()>=12000000) return false;\n            rays.push_back")]:
        check(code.count(old)==1,"Learner drift")
        code = code.replace(old,new)
    file = out/"bounded.cpp"
    with file.open("x") as f:
        f.write(code)
    exe = out/"learn"
    subprocess.run(["/usr/bin/clang++","-std=c++17","-O3",file,"-o",exe],check=True,timeout=60)
    return exe


def validate(x):
    check(x.shape==(350000,16) and np.isfinite(x).all() and
          (x[:,(3,11,15)]==0).all() and (x[:,4:8]>=0).all() and
          (x[:,4:8]<=1).all() and x[:,7].max()<1, "Invalid model")
    a,b,c,d,e,f = x[:,[8,9,10,12,13,14]].astype(float).T
    check((a>0).all() and (a*b>d*d).all() and
          (a*b*c+2*d*e*f>a*f*f+b*e*e+c*d*d).all(), "Non-positive covariance")


def inputs(scene,width):
    level = json.loads((PACK/"report.json").read_bytes())["scenes"][scene]["levels"][str(width)]
    w,h = level["size"]
    check((w,h)==source.level_size(fit.PINS[scene][0],width) and len(level["frames"])==255,"Level shape")
    file = PACK/f"{scene}-{width}.npy"
    pin(file,level["poses"])
    poses = np.load(file,allow_pickle=False)
    check(poses.shape==(255,16) and np.isfinite(poses).all(),"Pose shape")
    rgb = file.with_suffix(".rgb")
    check(rgb.is_file() and not rgb.is_symlink() and rgb.stat().st_size==255*h*w*3,"Target size")
    return poses,np.memmap(rgb,mode="r",dtype="u1",shape=(255,h,w,3)),level


def target(inputs,index):
    poses,images,level = inputs
    frame = images[index]
    check(sha256(frame).hexdigest()==level["frames"][index],"Changed target")
    return poses[index],frame


def score(scene,points,meta,out,renderer):
    records = []
    for w in (640,1024):
        h = w*9//16
        grid = inputs(scene,fit.PINS[scene][0][0] if w==640 else w)
        for i in ablate.ref.INPUTS[scene][3]:
            pose,photo = target(grid,i)
            scale = w/photo.shape[1]
            lens = np.array([*pose[12:14]*scale,(pose[14]+.5)*scale-.5,
                             (pose[15]+.5-photo.shape[0]/2)*scale+(h-1)/2])
            rgb,proof = ablate.raster(renderer,points,w,h,pose[:9].reshape(3,3),pose[9:12],lens)
            if w==640:
                gold = ablate.ref.crop(photo)
            else:
                start = (photo.shape[0]-h)/2
                j = int(start)
                gold = (1-start+j)*photo[j:j+h].astype(float)+(start-j)*photo[j+1:j+1+h]
            m = ablate.ref.metrics(rgb,gold)
            file = out/f"{scene}-{i}-{w}.png"
            with file.open("xb") as f:
                Image.fromarray(rgb).save(f,format="PNG")
            rec = dict(scene=scene,view=i,width=w,psnr=m["psnr"],ssim=m["ssim"],mae=m["mae"],
                       lens=lens.tolist(),target=sha256(photo).hexdigest(),png=digest(file),**proof)
            print(scene,i,w,m["psnr"],m["ssim"],flush=True)
            records.append(rec)
    return records


def run(scene,args,order,exe,renderer):
    out = args.out
    parent = json.loads((args.parent/"report.json").read_bytes())
    entry, = [r for r in parent["scenes"] if r["scene"]==scene]
    src,meta = [args.parent/(scene+suffix) for suffix in (".bin",".json")]
    pin(src,entry["binary"])
    pin(meta,entry["cameras"])
    pin(source.BASE/meta.name,entry["cameras"])
    before = np.fromfile(src,"<f4").reshape(-1,16)
    validate(before)
    path = out/src.name
    rays = []
    if order:
        grid = inputs(scene,args.width)
        w,h = grid[2]["size"]
        record = out/(scene+".rays")
        with path.open("xb") as stream,record.open("xb") as log, subprocess.Popen(
                [exe],stdin=subprocess.PIPE,stdout=stream,stderr=log) as child:
            child.stdin.write(np.array([len(before),w,h,len(order),5],"<i4").tobytes())
            child.stdin.write(before.tobytes())
            for pos,i in enumerate(order,1):
                camera,pixels = target(grid,i)
                child.stdin.write(camera.astype("<f4").tobytes())
                child.stdin.write((pixels.astype("<f4")/255).tobytes())
                if pos%51==0:
                    budget(out)
                    print(scene,w,pos,flush=True)
            child.stdin.close()
            check(child.wait(timeout=90)==0,"Training failed")
        rays = list(map(int,record.read_text().splitlines()))
        check(len(rays)==len(order) and 0<min(rays)<=max(rays)<=12000000,"Ray limit")
    else:
        with path.open("xb") as stream:
            stream.write(before.tobytes())
    points = np.fromfile(path,"<f4").reshape(-1,16)
    validate(points)
    check(np.array_equal(points[:,:4],before[:,:4]) and bool(order)==bool(np.any(points!=before)),"Model identity")
    with (out/meta.name).open("xb") as handle:
        handle.write(meta.read_bytes())
    scores = score(scene,points,meta,out,renderer)
    return dict(scene=scene,rows=len(points),binary=digest(path),cameras=entry["cameras"],scores=scores,
                train_targets=255,optimization_reads=len(order),score_reads=4,raw_reads=0,dev_reads=0,
                final_reads=0,source_train_jpegs=255,rays=rays)


def main(args):
    out = args.out
    os.umask(0o077)
    out.mkdir(mode=0o700)
    start = monotonic()
    budget(out)
    for name,p in SOURCES.items():
        pin(ROOT/name,p)
    pin(PACK/"report.json",PACK_SHA)
    pin(args.parent/"report.json",args.pin)
    pin(source.BASE/"report.json",source.BASE_SHA)
    parent = json.loads((args.parent/"report.json").read_bytes())
    check(parent["status"]=="PASS" and args.width in ((0,384,640) if args.pin==source.BASE_SHA else (640,1024)),
          "Unexpected level")
    epoch = 4 if args.pin==source.BASE_SHA else 5
    if epoch==5:
        check(parent["source"]==digest(Path(__file__)) and parent["parent"]==source.BASE_SHA and
              parent["width"]==640 and parent["steps"]==255 and parent["pack"]==PACK_SHA,"Parent schedule")
    rng = np.random.default_rng(20402)
    order = [rng.permutation(255).tolist() for _ in range(epoch)][-1] if args.width else []
    check(not order or sorted(order)==list(range(255)),"Missing exposure")
    exe = learner(out)
    renderer = ablate.compile_checked(out)
    with ThreadPoolExecutor(2) as pool:
        scenes = list(pool.map(lambda s:run(s,args,order,exe,renderer),source.ARCHIVES))
    budget(out)
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss + 2*resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    check(rss<=13<<30 and sum(p.stat().st_size for p in out.iterdir())<128<<20,"Resource cap")
    fit.write(out/"report.json",dict(status="PASS",source=digest(Path(__file__)),sources=SOURCES,pack=PACK_SHA,
              parent=args.pin,width=args.width,steps=len(order),order=order,epoch=epoch if order else 3,
              learner=digest(out/"bounded.cpp"),binary=digest(exe),renderer=digest(renderer),scenes=scenes,
              conservative_peak_rss=rss,elapsed=monotonic()-start,dev_reads=0,final_reads=0))


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--width",type=int,choices=(0,384,640,1024),required=True)
    cli.add_argument("--parent",type=Path,default=source.BASE)
    cli.add_argument("--pin",default=source.BASE_SHA)
    cli.add_argument("--out",required=True,type=Path)
    main(cli.parse_args())

