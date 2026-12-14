"""Independent Phase 567 native camera and target-pyramid audit."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path

import fit
import numpy as np


def check(condition, message):
    if not condition:
        raise ValueError(message)


def verify(root, expected):
    raw = (root/"report.json").read_bytes()
    check(sha256(raw).hexdigest()==expected,"Preparation receipt changed")
    receipt=json.loads(raw)
    check(receipt["status"]=="PASS" and receipt["dev_reads"]==receipt["final_reads"]==0,"Preparation failed or out of scope")
    result={}
    for scene in ("room","kitchen"):
        rows=receipt["scenes"][scene]
        check(rows["training_photo_reads"]==rows["anchor_matches"]==255,"Training scope")
        _,_,expected_poses,_,_=fit.load(scene,False)
        old_width,old_height=rows["anchor_size"]
        max_error=0.
        aggregate=0
        for width,level in rows["levels"].items():
            npy=root/f"{scene}-{width}.npy"
            check(sha256(npy.read_bytes()).hexdigest()==level["poses"],"Pose bytes changed")
            actual=np.load(npy,allow_pickle=False)
            w,h=level["size"]
            iw,ih=rows["native_size"]
            check(w==int(width) and w<=iw and h<=ih and h==round(w*old_height/old_width),"Resolution, aspect or source size")
            check(actual.shape==(255,16) and np.array_equal(actual[:,:12],expected_poses[:,:12]),"Pose moved")
            scale=np.array([w/old_width,h/old_height])
            desired=np.column_stack((expected_poses[:,12:14]*scale,(expected_poses[:,14:16]+.5)*scale-.5))
            error=float(np.max(np.abs(actual[:,12:]-desired)))
            check(error<1e-9,"Calibration drift")
            max_error=max(error,max_error)
            rotations=actual[:,:9].reshape(-1,3,3)
            check(np.max(np.abs(rotations@np.swapaxes(rotations,1,2)-np.eye(3)))<2e-6 and
                  np.min(np.linalg.det(rotations))>0.99999,"Invalid pose orientation")
            path=root/f"{scene}-{width}.rgb"
            check(path.stat().st_size==w*h*3*255 and len(level["frames"])==255,"RGB aperture")
            digest=sha256()
            with path.open("rb") as stream:
                for pin in level["frames"]:
                    payload=stream.read(w*h*3)
                    check(sha256(payload).hexdigest()==pin,"RGB frame changed")
                    digest.update(payload)
            check(digest.hexdigest()==level["rgb"],"Aggregate RGB mismatch")
            aggregate+=path.stat().st_size
        result[scene]=dict(poses=255, max_intrinsics_error_px=max_error,
                           source_size=rows["native_size"],target_bytes=aggregate,levels=sorted(map(int,rows["levels"])))
    return result


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--targets",type=Path,required=True)
    parser.add_argument("--sha256",required=True)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    os.umask(0o077)
    run=verify(args.targets,args.sha256)
    with args.out.open("x") as stream:
        json.dump(dict(status="PASS",targets=args.sha256,scenes=run),stream,indent=2,allow_nan=False)
