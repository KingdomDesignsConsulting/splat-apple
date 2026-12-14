"""Render private matched novel views from the frozen base and directional fits."""
import argparse
import json
import os
from pathlib import Path
from hashlib import sha256

import ablate
import cleanup581
import fit
import numpy as np
from PIL import Image
import reference

PINS = {
    "room": "4fe0a831b8b07e3dcec8c887ac72160eac06f903b5a4249fac874042e01889f2",
    "kitchen": "e6be70de79540254a487bb0de5f44afaf6ae95a1ad2f1cec8700ff7663557572",
}
SIDE = {
    "room": "86eec80093444448b03d02dc138f5d8272b3790301490dd6c820b874931bb8ba",
    "kitchen": "64d7703f0949ae50d16da3aab8ddc4860555b0c41752c096b5a97f831de4d5ac",
}


def output(path,image):
    with path.open("xb") as file:
        Image.fromarray(image).save(file,format="PNG")
    return sha256(path.read_bytes()).hexdigest()


def run(scene, args, renderer):
    model=fit.DATA/"phase501-refine-20261214-201332"
    info=json.loads(reference.preview.read_verified(model/"report.json",cleanup581.BASE_REPORT,1<<20))
    row,=[x for x in info["scenes"] if x["scene"]==scene]
    points=np.frombuffer(reference.preview.read_verified(model/(scene+".bin"),row["binary"],350000*64),"<f4").reshape(-1,16)
    camera=json.loads(reference.preview.read_verified(model/(scene+".json"),row["cameras"],1<<20))
    loc=args.moments/f"phase571-direction-20261214-222607-{scene}"
    record=json.loads(reference.preview.read_verified(loc/"report.json",PINS[scene],1<<22))
    fit.check(record["status"]=="PASS","Directional receipt failed")
    side=np.frombuffer(reference.preview.read_verified(loc/"candidate.f32",SIDE[scene],350000*48),"<f4").reshape(-1,4,3)
    check=fit.check
    check(side.shape==(350000,4,3),"Directional size")
    evidence=[]
    for i in reference.INPUTS[scene][3]:
        pose=np.array(camera["poses"][i])
        axes=pose[:9].reshape(3,3)
        eye=pose[9:12] + .045*axes[0] + .08*axes[2]
        angle=.10
        rotation=np.array([[np.cos(angle),0,-np.sin(angle)],[0,1,0],[np.sin(angle),0,np.cos(angle)]])@axes
        lens=pose[12:16].copy()
        scale=640/camera["width"]
        lens[:2]*=1.15*scale
        lens[2:]=(lens[2:]+.5-np.array([camera["width"],camera["height"]])/2)*(1.15*scale)+[319.5,179.5]
        direction=(eye-points[:,:3]).astype(np.float32)
        direction/=np.maximum(np.linalg.norm(direction,axis=1,keepdims=True),1e-12)
        delta=side[:,0]+np.einsum("ni,nij->nj",direction,side[:,1:])
        modified=points.copy()
        modified[:,4:7]=np.clip(modified[:,4:7]+np.clip(delta,-.16,.16),0,1)
        a,p=ablate.raster(renderer,points,640,360,rotation,eye,lens)
        b,q=ablate.raster(renderer,modified,640,360,rotation,eye,lens)
        values=dict(camera=i,original=output(args.out/f"{scene}-{i}-control.png",a),
                    directional=output(args.out/f"{scene}-{i}-direction.png",b),
                    mean_abs_rgb=float(np.mean(np.abs(a.astype(float)-b))/255),base=p,candidate=q)
        check(p==q,"Appearance altered coverage")
        evidence.append(values)
    return evidence


if __name__=="__main__":
    os.umask(0o077)
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--moments",type=Path,required=True)
    cli.add_argument("--out",type=Path,required=True)
    args=cli.parse_args()
    args.out.mkdir(mode=0o700)
    exe=ablate.compile_checked(args.out)
    report={scene:run(scene,args,exe) for scene in ("room","kitchen")}
    fit.write(args.out/"report.json",dict(status="PASS",source=fit.digest(Path(__file__)),
                                         reads=dict(train_images=0,dev=0,final=0),scenes=report))
