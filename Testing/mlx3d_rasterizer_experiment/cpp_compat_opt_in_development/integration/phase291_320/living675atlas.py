"""Audit additional training-only bridge landmarks in the unchanged world coordinate system."""
import argparse
from collections import Counter, defaultdict
import json
import os
from pathlib import Path
import living672bridge as prior
from living672bridge import digest, receipt, require, write_stage

SOURCE = "ab8428688a55193d032927435caa3c22e1bc7c821d947c737f2aa3be813fb7b0"
MIN_CONNECTION = 50
MIN_TRACK = 3
MIN_SPACING = 20
MAX_NATIVE_ERROR = 4.

def main(a):
    os.umask(0o077)
    require(digest(Path(prior.__file__))==SOURCE,"Frozen bridge source")
    import numpy as np
    import pycolmap as pc
    report=receipt(a.mapping,prior.MAP)
    timeline=receipt(a.timeline,prior.BRIDGE_EXPORT)
    require(report["chosen"]==0 and report["export"]==prior.BRIDGE_EXPORT and not report["test_reads"] and
        timeline["evaluation_reads"]==0,"Training-only map")
    full_dir=a.mapping/"models"/"0"
    trim_dir=a.mapping/"originals"
    require({p.name:digest(p) for p in full_dir.iterdir() if p.is_file()}==report["files"] and
        {p.name:digest(p) for p in trim_dir.iterdir() if p.is_file()}==report["trim_files"],"Exact maps")
    full=pc.Reconstruction(str(full_dir)); trim=pc.Reconstruction(str(trim_dir))
    require(full.num_reg_images()==988 and full.num_points3D()==133853 and trim.num_points3D()==70582 and
        trim.num_reg_images()==250,"Frozen counts")
    require(all(pid in full.points3D and full.points3D[pid].xyz.tobytes()==p.xyz.tobytes()
        for pid,p in trim.points3D.items()),"Exact retained world coordinates")
    indices={r["name"]:r["source_frame"] for r in timeline["frames"]+timeline["originals"]}
    require(len(indices)==len(set(indices.values()))==1143,"Unique raw frames")
    retained=set(trim.points3D)
    all_points=set(full.points3D)
    view_meta={}; observations=defaultdict(list); duplicate_points=set()
    for view in full.images.values():
        cam=full.cameras[view.camera_id]
        require(cam.model==pc.CameraModelId.PINHOLE and cam.width/cam.height==16/9,"Pinned lens")
        scale=3840/cam.width
        pairs=[(int(p.point3D_id),p.xy) for p in view.points2D if p.has_point3D()]
        ids=[p for p,_ in pairs]
        require(all(i in all_points for i in ids),"Linked observations")
        duplicates={i for i,n in Counter(ids).items() if n>1}
        duplicate_points.update(duplicates-retained)
        pairs=[(i,uv) for i,uv in pairs if i not in duplicates]
        ids=[i for i,_ in pairs]
        xyz=np.asarray([full.points3D[i].xyz for i in ids])
        measured=np.asarray([uv for _,uv in pairs])
        m=view.cam_from_world().matrix()
        q=xyz@m[:,:3].T+m[:,3]
        positive=q[:,2]>0
        uv=q[:,:2]/np.where(positive,q[:,2],1)[:,None]*cam.params[:2]+cam.params[2:]
        error=np.linalg.norm((uv-measured)*scale,axis=1)
        good=positive & (error<=MAX_NATIVE_ERROR)
        count=sum(bool(g) and i in retained for i,g in zip(ids,good,strict=True))
        connected=count>=MIN_CONNECTION
        view_meta[int(view.image_id)]=dict(source_frame=indices[view.name],original=view.image_id in trim.images,
            connected=connected,retained_native_inliers=count)
        if connected:
            for i,e,p in zip(ids,error,positive,strict=True):
                if i not in retained:
                    observations[i].append((int(view.image_id),float(e),bool(p)))
    selected=[]
    for pid,points in observations.items():
        frames=[view_meta[i]["source_frame"] for i,_,_ in points]
        if pid in duplicate_points or len(points)<MIN_TRACK or max(frames)-min(frames)<MIN_SPACING or not all(p for _,_,p in points):
            continue
        errors=[e for _,e,_ in points]
        p95=float(np.quantile(errors,.95))
        if p95>MAX_NATIVE_ERROR: continue
        selected.append(dict(point=pid,views=sorted(i for i,_,_ in points),native_p95=p95,
            span=max(frames)-min(frames),original_support=sum(view_meta[i]["original"] for i,_,_ in points)))
    selected.sort(key=lambda r:r["point"])
    a.out.mkdir(mode=0o700)
    index=a.out/"index.json"
    with index.open("x") as f: json.dump(selected,f,sort_keys=True,separators=(",",":"));f.write("\n")
    output=dict(status="PASS",phase=675,source=digest(Path(__file__)),map=prior.MAP,
        retained_points=len(retained),full_points=len(all_points),additional_points=len(selected),
        bridge_only_points=sum(r["original_support"]==0 for r in selected),
        connected_views=sum(r["connected"] for r in view_meta.values()),
        connected_bridges=sum(r["connected"] and not r["original"] for r in view_meta.values()),
        additional_observations=sum(len(r["views"]) for r in selected),duplicate_additional_points=len(duplicate_points),
        indexed_views=len({i for r in selected for i in r["views"]}),
        minimum_connection=MIN_CONNECTION,minimum_track=MIN_TRACK,minimum_span=MIN_SPACING,
        native_error_ceiling=MAX_NATIVE_ERROR,index=digest(index),training_use=False,gpu=False,test_pixel_reads=0)
    write_stage(a.out/"report.json",**output)
    print(json.dumps(output))
if __name__=="__main__":
    cli=argparse.ArgumentParser()
    for name in ("mapping","timeline","out"): cli.add_argument("--"+name,type=Path,required=True)
    main(cli.parse_args())
