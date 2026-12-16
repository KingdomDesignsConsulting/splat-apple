"""Read back the retained first mapper and run full-graph mapper with the corrected image property."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import resource
import signal
from time import monotonic
import living657full as full
from living657full import first,base,digest,write_stage,require

FULL="e5cac712f0e07409b710623cda4b25c2e1334a79559d6411076bf8fe3b339e5b"
TREE="3c60a2927c2c7f572b9079d76cf3492e4aaa54eb101ddb01b5b799c091aa8be0"
LOG="ac173b83e6957b3ab04b54498a8a69cd447a2de1211f891686c94b96a01cd0c8"
NAMES=first.NAMES
SIZE=first.SIZE


def inspect(pc,np,path):
    recon=pc.Reconstruction(str(path))
    summary=base.model_inventory(np,recon,NAMES)
    require(summary["camera"]["size"]==list(SIZE),"Map size")
    registered=sorted(recon.reg_image_ids(),key=lambda i:recon.image(i).name)
    counts=[int(recon.image(i).num_points3D) for i in registered]
    centers=np.asarray([recon.image(i).projection_center() for i in registered])
    require(np.isfinite(centers).all() and len(centers)>=2 and min(counts)>0,"Invalid centers")
    distances=np.linalg.norm(np.diff(centers,axis=0),axis=1)
    median=np.median(distances)
    require(median>0 and sum(counts)==summary["observations"],"Backlinks")
    errors=np.array([p.error for p in recon.points3D.values()])
    require(np.isfinite(errors).all() and np.min(errors)>=0,"Point error")
    summary.update(counts=counts,total=len(counts),reprojection=np.percentile(errors,[50,90,99]).tolist(),
                   mean_error=float(recon.compute_mean_reprojection_error()),
                   min_support=min(counts),spacing=np.percentile(distances,[0,5,50,95,100]).tolist(),
                   collapsed=int((distances<.01*median).sum()),large_jumps=int((distances>10*median).sum()))
    return summary


def readback(pc,np,root,out):
    require(digest(root.with_suffix(".log"))==LOG,"Initial log")
    models=root/"models"
    tree="".join(f"{f.relative_to(root)} {digest(f)}\n" for f in sorted(models.glob("*/*")))
    require(sha256(tree.encode()).hexdigest()==TREE,"Model bytes")
    stats={}
    for key in range(10):
        path=models/str(key)
        r=inspect(pc,np,path)
        stats[key]={k:r[k] for k in ("total","points","observations","min_support","camera",
                   "mean_error","collapsed","large_jumps","single_camera_tracks")}
        stats[key]["names"]=r["registered_names"]
        stats[key]["files"]={f.name:digest(f) for f in path.iterdir()}
    return dict(original_exit=1,original_log=LOG,tree=TREE,models=stats,disposition="FRAGMENTED")


def main(a):
    signal.alarm(1790)
    start=monotonic()
    os.umask(0o077)
    out=a.out.resolve()
    out.mkdir(mode=0o700)
    first.limits(out)
    require(digest(Path(full.__file__))==FULL and digest(Path(first.__file__))==full.RUNNER and
            digest(Path(base.__file__))==first.LEGACY,"Frozen helper")
    require(os.environ.get("OMP_NUM_THREADS")=="3" and all(os.environ.get(k)=="1"
            for k in ("OPENBLAS_NUM_THREADS","VECLIB_MAXIMUM_THREADS","MKL_NUM_THREADS")),"Threads")
    base.authenticate_pycolmap(a.wheel)
    import numpy as np
    import pycolmap as pc
    require(pc.__version__=="3.13.0" and not pc.has_cuda,"CPU runtime")
    pc.set_random_seed(17)
    if a.stage=="readback":
        result=readback(pc,np,a.provisional,out)
    else:
        report=a.match/"report.json"
        require(digest(report)==a.match_sha,"Exhaustive pin")
        r=json.loads(report.read_bytes())
        require(r["stage"]=="exhaustive" and r["status"]=="PASS" and r["script"]==FULL and
                r["sequential"]==full.MATCH and r["input"]==first.SET and r["prepared"]==full.PREP,"Lineage")
        first.authenticated(a.prepared,full.PREP,"prepare")
        images=(a.prepared/"images").resolve()
        first.check_set(images)
        require(sorted(x.name for x in images.iterdir())==first.NAMES,"Image set")
        # Reuse the frozen incremental mapper with only the PyCOLMAP API readback corrected.
        first.inspect=inspect
        result=first.mapping(pc,np,images,a.match/"training.db",r["database"],out)
        first.check_set(images)
        result["match"]=a.match_sha
    first.limits(out)
    write_stage(out/"report.json",stage=a.stage,status="PASS",script=digest(Path(__file__)),helper=full.RUNNER,
                wheel=base.WHEEL_SHA256,full=FULL,prepared=full.PREP,sequential=full.MATCH,
                input=first.SET,threads=3,seed=17,test_reads=0,gpu=False,elapsed=monotonic()-start,
                rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,**result)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("stage",choices=["readback","mapfull"])
    cli.add_argument("--wheel",type=Path,required=True)
    cli.add_argument("--out",type=Path,required=True)
    cli.add_argument("--provisional",type=Path)
    cli.add_argument("--prepared",type=Path)
    cli.add_argument("--match",type=Path)
    cli.add_argument("--match-sha")
    main(cli.parse_args())

