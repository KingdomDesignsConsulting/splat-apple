"""Private readback of guarded HD Flight frames on matched training targets."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import sys

import numpy as np
from PIL import Image

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import diagnose

PREPARATION = "52d818623b6a17e8a2df02678296136b78f80164b7d136374460ecc657bdb77b"
CAP = 48_000_000
ANCHORS = {"room": (138,168), "kitchen": (90,49)}


def read_json(path, expected):
    b = path.read_bytes()
    if expected and sha256(b).hexdigest()!=expected:
        raise ValueError("Receipt identity")
    return json.loads(b)


def verify(raw, pin):
    if sha256(raw).hexdigest()!=pin:
        raise ValueError("Unexpected frame bytes")


def target(prepared, proof, scene, camera):
    size=proof["scenes"][scene]["levels"]["1024"]
    w,h=size["size"]
    stride=w*h*3
    with (prepared/f"{scene}-1024.rgb").open("rb") as f:
        f.seek(camera*stride)
        raw=f.read(stride)
    verify(raw,size["frames"][camera])
    rgb=np.frombuffer(raw,np.uint8).reshape(h,w,3)
    y=(h-576)/2
    offset=int(y)
    portion=y-offset
    return (1-portion)*rgb[offset:offset+576].astype(float)+portion*rgb[offset+1:offset+577]


def sample(root,pin,prepared,proof,binary):
    receipt=read_json(root/"receipt.json",pin)
    if (receipt["status"]!="PASS" or receipt["lock_events"][-1]["event"]!="owner_closed" or
        receipt["inventory"]["files"]["Splat Apple.app/Contents/MacOS/SplatApple"]!=binary):
        raise ValueError("Signed job or lease mismatch")
    stats=read_json(root/"frames/stats.json",receipt["stats_sha256"])
    w,h=stats["width"],stats["height"]
    scene=stats["scene"]
    if (w,h) not in ((1920,1080),(3840,2160)):
        raise ValueError("Unexpected benchmark resolution")
    if (tuple(stats["anchors"])!=ANCHORS[scene] or max(stats["area"])>CAP
        or len(stats["ms"])!=180 or stats["hashes"]!=receipt["outputs"]["hashes"]):
        raise ValueError("Incomplete benchmark evidence")
    output=[]
    for camera in ANCHORS[scene]:
        name=f"{camera}.bgra"
        raw=(root/"frames"/name).read_bytes()
        verify(raw,stats["hashes"][name])
        pixels=np.frombuffer(raw,np.uint8).reshape(h,w,4)
        if not np.all(pixels[:,:,3]==255):
            raise ValueError("Nonopaque capture")
        image=np.asarray(Image.fromarray(pixels[:,:,2::-1]).resize((1024,576),Image.Resampling.LANCZOS))
        score=diagnose.metrics(image,target(prepared,proof,scene,camera))
        p=image.astype(float) @ np.array([.2126,.7152,.0722])
        t=target(prepared,proof,scene,camera) @ np.array([.2126,.7152,.0722])
        edge=float(np.sqrt(np.mean(np.diff(p-t,axis=1)**2)+np.mean(np.diff(p-t,axis=0)**2)))
        output.append(dict(camera=camera,psnr=score["psnr"],ssim=score["ssim"],edge_residual=edge,digest=stats["hashes"][name]))
    return dict(receipt=pin,w=w,h=h,scene=scene,median_ms=stats["median_ms"],
                p95_ms=stats["p95_ms"],p99_ms=stats["p99_ms"],worst_ms=stats["max_ms"],
                fps=stats["fps"],area=max(stats["area"]),scale=min(stats["attenuation"]),
                allocated=max(stats["allocated"]),rss=max(stats["rss"]),anchors=output)


if __name__=="__main__":
    os.umask(0o077)
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--prepared",type=Path,required=True)
    cli.add_argument("--run",nargs=2,action="append",required=True)
    cli.add_argument("--binary",required=True)
    cli.add_argument("--out",type=Path,required=True)
    a=cli.parse_args()
    p=read_json(a.prepared/"report.json",PREPARATION)
    if not (p["status"]=="PASS" and p["dev_reads"]==p["final_reads"]==0):
        raise ValueError("Preparation scope")
    rows=[sample(Path(folder),pin,a.prepared,p,a.binary) for folder,pin in a.run]
    with a.out.open("x") as f:
        json.dump(dict(status="PASS",scope="four training anchors",binary=a.binary,rows=rows),f,indent=2,allow_nan=False)
