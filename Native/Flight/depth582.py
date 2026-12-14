"""Compare learned foreground splat centers with nearby observed sparse depths."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path

import cleanup581
import fit
import numpy as np
import reference
from scipy.spatial import cKDTree


def compare(xyz, pose, observed, rows):
    uv, z = fit.project(xyz[observed],pose)
    keep=z>.04
    uv,z=uv[keep],z[keep]
    q,d=fit.project(rows[:,:3],pose)
    visible=(d>.04)&(rows[:,7]>=.08)&np.isfinite(q).all(1)
    index=np.flatnonzero(visible)
    distances,neighbors=cKDTree(uv).query(q[index],k=3)
    mapped=z[neighbors]
    relative_range=np.ptp(mapped,axis=1)/np.maximum(mapped.min(1),.04)
    eligible=(distances[:,2]<=4)&(relative_range<.04)
    comparison=np.median(mapped[eligible],axis=1)
    ratio=d[index[eligible]]/comparison
    return dict(spatially_comparable=int(eligible.sum()), severe_foreground=int(np.sum(ratio<.85)),
                severe_background=int(np.sum(ratio>1.15)), ratio=np.quantile(ratio,[.02,.5,.98]).tolist())


def main():
    os.umask(0o077)
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    model=fit.DATA/"phase501-refine-20261214-201332"
    summary=json.loads(reference.preview.read_verified(model/"report.json",cleanup581.BASE_REPORT,1<<20))
    results={}
    for info in summary["scenes"]:
        scene=info["scene"]
        bytes_=reference.preview.read_verified(model/(scene+".bin"),info["binary"],350000*64)
        rows=np.frombuffer(bytes_,"<f4").reshape(350000,16)[:330000]
        xyz,_,poses,tracks,_=fit.load(scene,False)
        rows_out=[compare(xyz,poses[i],tracks[i],rows) for i in reference.INPUTS[scene][3]]
        results[scene]=rows_out
    fit.write(args.out,dict(status="PASS",source=sha256(Path(__file__).read_bytes()).hexdigest(),
                            reads=dict(train_images=0,development=0,final=0),anchors=results))


if __name__=="__main__":
    main()
