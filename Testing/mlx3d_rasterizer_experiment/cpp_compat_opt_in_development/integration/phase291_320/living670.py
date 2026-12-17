"""Bounded two-hop CPU re-anchoring with independent map-point replenishment."""
import argparse
from contextlib import closing
import json
import math
import os
from pathlib import Path
import signal
import subprocess

import living669short as short
from living669short import digest, require, receipt, write_stage

SHORT = "c5976e9ccb8ff5c80c0cf970bb22044b00daebeb2deed83c66b9674332895f30"
SHORT_CONTROL = "c899a731989a45c6a7ecafa5044dfebe101384bf4cd785fa9d9ba53ce18fddc3"
PRIOR = "27a7eeaa965ed36f002627ec863cc251cee4ebfc01f1a9a176da5d615b332acc"
NATIVE_CONTROL = "e351e21e35f138b8ada3fc27a294ce681cf876496468b2c2c031bba4450ec6bf"
WINDOW = 35
REQUIRED = 4


def audit_truth(np, view, pose, uv, xyz, k, diameter):
    m,g = pose.matrix(),view.cam_from_world().matrix()
    relative = m[:,:3]@g[:,:3].T
    angle = math.degrees(math.acos(float(np.clip((np.trace(relative)-1)/2,-1,1))))
    center = float(np.linalg.norm(-m[:,:3].T@m[:,3]-view.projection_center())/diameter)
    q = xyz@g[:,:3].T+g[:,3]
    positive = q[:,2]>0
    projected = q[:,:2]/np.where(positive,q[:,2],1)[:,None]*np.array(k[:2])+k[2:]
    agreement = float(np.mean(positive & (np.linalg.norm(uv-projected,axis=1)<=8)))
    return dict(angle_deg=angle,relative_center=center,true_projection_agreement=agreement,
                passed=bool(angle<=2 and center<=.01 and agreement>=.9))


def transport(cv,np,pc,api,camera,frames,anchor,key):
    def evidence(_,pose,quality,uv,xyz,ids):
        if pose is None:
            return None
        mask = short.inliers(np,pc,api,camera,pose,quality,uv,xyz)
        return (uv[mask],xyz[mask],ids[mask])
    _,pose,quality,points = short.propagate(
        cv,np,camera,api,((key if i==len(frames)-1 else None,v) for i,v in enumerate(frames)),
        anchor,evidence)[0]
    return pose,quality,points


def restart(np,api,train,camera,references,queries,qid,pool,mid,quality,inherited):
    # Independently match real endpoint descriptors against the original frozen
    # map. The accepted pose is used as a geometric consistency check only.
    query = api.table_array(queries,"descriptors",qid,np.uint8,{128})
    xy = api.table_array(queries,"keypoints",qid,np.float32,{2,4,6})[:,:2]
    candidate,_ = short.previous.correspondences(api,references,query,pool)
    pairs = candidate[-1][2]
    require(candidate[-1][0] is None,"Independent all-reference consensus")
    p = np.asarray([point for _,point in pairs],dtype=np.uint64)
    uv = np.asarray([xy[q] for q,_ in pairs],dtype=float).reshape(-1,2)
    xyz = np.asarray([train.points3D[int(point)].xyz for point in p],dtype=float).reshape(-1,3)
    m,k = mid.matrix(),camera.params
    coordinates = xyz@m[:,:3].T+m[:,3]
    positive = coordinates[:,2]>0
    projected = coordinates[:,:2]/np.where(positive,coordinates[:,2],1)[:,None]*k[:2]+k[2:]
    valid = positive & (np.linalg.norm(uv-projected,axis=1)<=api.MAX_ERROR)
    uv,xyz,p = uv[valid],xyz[valid],p[valid]
    old_uv,old_xyz,old_p = inherited
    fresh = set(p.tolist())
    inherited_only = np.array([i not in fresh for i in old_p],dtype=bool)
    uv = np.concatenate((uv,old_uv[inherited_only]))
    xyz = np.concatenate((xyz,old_xyz[inherited_only]))
    ids = np.concatenate((p,old_p[inherited_only]))
    _,keep = np.unique(np.rint(uv*.5-.5).astype(int),axis=0,return_index=True)
    keep.sort()
    require(len(set(ids[keep].tolist()))==len(keep),"Unique re-anchored points")
    counts = dict(inherited=len(old_p),independently_observed=len(p),
                  independently_observed_kept=int((keep<len(p)).sum()),usable=len(keep))
    return (mid,quality,uv[keep],xyz[keep],ids[keep],counts),counts


def training_transport(a,photos,pairs):
    require(digest(a.inventory)==a.inventory_sha,"Transport inventory")
    inv = json.loads(a.inventory.read_bytes())
    require(inv["manifest"]==short.TRAIN_MANIFEST and inv["native_receipt"]==NATIVE_CONTROL,
            "Frozen native transport ancestry")
    native=receipt(a.decoded,NATIVE_CONTROL)
    require(native["stage"]=="validate" and native["evaluation"] is None and not native["gpu"] and
            native["map"]==a.map_sha and native["transport"]=="consecutive-native-frames","Native transport lineage")
    bounds = [tuple(photos[x]["source_frame"] for x in names) for names in pairs]
    require(all(0<=k<j<i<=5711 and max(i-j,j-k)<=WINDOW for i,j,k in bounds),"Train hop bounds")
    frames = sorted({i for first,_,last in bounds for i in range(last,first+1)})
    paths = {}
    for i in frames:
        record=inv["frames"][str(i)]
        name=record["name"]
        path=a.decoded/"train-tracking-only"/name
        require(name.startswith("Train_") and Path(name).name==name and not path.is_symlink() and
                digest(path)==record["sha256"],"Exact native train frame")
        paths[i]=path
    for name in {n for pair in pairs for n in pair}:
        entry=photos[name]
        require(digest(paths[entry["source_frame"]])==entry["sha256"],"Frozen train endpoint")
    return paths,bounds


def main(a):
    os.umask(0o077)
    signal.alarm(600)
    prior_module=short.previous
    require(all(os.environ.get(k)=="1" for k in prior_module.THREADS),"CPU thread bounds")
    require(digest(Path(short.__file__))==SHORT and digest(Path(prior_module.__file__))==short.SOURCE and
            digest(Path(prior_module.base.__file__))==prior_module.BASE and
            digest(Path(__file__).with_name("localize_phase326_room_dev.py"))==prior_module.LOCAL,"Frozen helpers")
    prior_module.base.authenticate_pycolmap(a.wheel)
    import cv2 as cv
    import numpy as np
    import pycolmap as pc
    from PIL import Image
    import localize_phase326_room_dev as api
    for k in prior_module.THREADS:
        os.environ[k]="1"
    cv.setNumThreads(0)
    cv.ocl.setUseOpenCL(False)
    require(cv.getNumThreads()==1 and not cv.ocl.useOpenCL() and cv.__version__=="5.0.0" and
            pc.__version__=="3.13.0" and not pc.has_cuda,"CPU runtimes")
    pc.set_random_seed(326)
    qualified=receipt(a.short_controls,SHORT_CONTROL)
    require(qualified["approved"] and qualified["script"]==SHORT and qualified["map"]==a.map_sha and
            qualified["accepted"]==4 and qualified["evaluation"] is None,"P669 train qualification")
    map_args=argparse.Namespace(**vars(a))
    map_args.stage="validate"
    map_args.validation=map_args.evaluation=None
    model,db,frozen,_,_=prior_module.freeze(map_args)
    original=receipt(a.controls,short.CONTROLS)
    k=original["intrinsics"]
    train=pc.Reconstruction(str(model))
    require(train.num_reg_images()==250 and train.cameras[1].params.tolist()==k,"Map and calibration")
    camera=pc.Camera(model="PINHOLE",width=3840,height=2160,params=k)
    views={im.name:im for im in train.images.values()}
    prior_module.limit(a.out.parent)
    a.out.mkdir(mode=0o700)

    def pixels(path):
        with Image.open(path) as image:
            require(image.size==(3840,2160),"Native image")
            return np.asarray(image.convert("L").resize((1920,1080),Image.Resampling.LANCZOS))

    def hop(paths,start,end,key,anchor):
        direction=1 if end>start else -1
        require(0<abs(end-start)<=WINDOW,"Bounded single hop")
        class FrameStream:
            def __len__(self):
                return abs(end-start)+1
            def __iter__(self):
                return (pixels(paths[i]) for i in range(start,end+direction,direction))
        return transport(cv,np,pc,api,camera,FrameStream(),anchor,key)

    if a.stage=="validate":
        require(a.evaluation is None and a.video is None and a.prior is None and a.validation is None,
                "Train-only control")
        require(digest(a.train_manifest)==short.TRAIN_MANIFEST,"Training timeline")
        photos=json.loads(a.train_manifest.read_bytes())["photos"]
        pairs=[tuple(f"LivingRoom_{x:04d}.jpg" for x in (i,i-1,i-2)) for i in short.CONTROL_IDS]
        paths,bounds=training_transport(a,photos,pairs)
        extent=float(np.linalg.norm(np.ptp([x.projection_center() for x in views.values()],axis=0)))
        rows=[]
        with closing(api.open_db(db)) as refs:
            for names,indices in zip(pairs,bounds,strict=True):
                row=dict(target=names[-1],hop_frames=[x-y for x,y in zip(indices[:-1],indices[1:])],passed=False)
                rows.append(row)
                first,mid,last=(views.get(n) for n in names)
                if first is None or mid is None or last is None:
                    row["reason"]="missing_mapped_control_view"
                    continue
                pool=[v for v in views.values() if v.image_id not in {first.image_id,mid.image_id,last.image_id}]
                anchor=short.direct_anchor(np,pc,api,train,camera,refs,refs,first.image_id,pool)
                if anchor is None:
                    row["reason"]="no_direct_anchor"
                    continue
                row["anchor_inliers"]=len(anchor[4])
                m,q,inherited=hop(paths,indices[0],indices[1],names[1],anchor)
                row["first_quality"]=q
                if m is None:
                    continue
                row["first_sanity"]=audit_truth(np,mid,m,*inherited[:2],k,extent)
                if not row["first_sanity"]["passed"]:
                    continue
                new,counts=restart(np,api,train,camera,refs,refs,mid.image_id,pool,m,q,inherited)
                row["restart"]=counts
                p,q,points=hop(paths,indices[1],indices[2],names[2],new)
                row["quality"]=q
                if p is not None:
                    row["sanity"]=audit_truth(np,last,p,*points[:2],k,extent)
                    row["passed"]=row["sanity"]["passed"]
                print(row,flush=True)
        count=sum(r["passed"] for r in rows)
        approved=count>=REQUIRED and all(
            r.get("first_sanity",{"passed":True})["passed"] and r.get("sanity",{"passed":True})["passed"]
            for r in rows)
        write_stage(a.out/"report.json",status="PASS",stage="validate",script=digest(Path(__file__)),
                    map=a.map_sha,short_controls=SHORT_CONTROL,evaluation=None,total=12,required=REQUIRED,
                    accepted=count,approved=approved,trials=rows,training_use=False,gpu=False)
        return

    gate=receipt(a.validation,a.validation_sha)
    require(gate["approved"] and gate["script"]==digest(Path(__file__)) and gate["map"]==a.map_sha and
            gate["stage"]=="validate" and gate["short_controls"]==SHORT_CONTROL and gate["accepted"]>=REQUIRED and
            gate["evaluation"] is None,"Need independent two-hop qualification")
    old=receipt(a.prior,PRIOR)
    prior=receipt(a.direct,short.DIRECT)
    ev=receipt(a.evaluation,prior_module.EVAL)
    require(old["map"]==a.map_sha and old["script"]==SHORT and old["validation"]==SHORT_CONTROL and
            old["evaluation"]==prior_module.EVAL and len(old["accepted"])==2 and len(old["rejected"])==22 and
            prior["accepted"][0]==old["accepted"][0],"Original accepted pose preservation")
    a0,a1=old["accepted"]
    i,j=a0["source_frame"],a1["source_frame"]
    direction=1 if j>i else -1
    candidate=min((r for r in old["rejected"] if 0<direction*(r["source_frame"]-j)<=WINDOW),
                  key=lambda r:abs(r["source_frame"]-j))
    last=candidate["source_frame"]
    require(0<abs(i-j)<=WINDOW and abs(i-last)<=2*WINDOW,"Bounded chronology")
    require(digest(a.video)==ev["video_sha256"] and digest(a.ffmpeg)==ev["ffmpeg"],"Exact heldout sources")
    db0=a.direct/"evaluation.db"
    require(digest(db0)==prior["eval_db"],"Sealed query features")
    extract=a.out/"tracking-only"
    extract.mkdir(mode=0o700)
    lo,hi=sorted((i,last))
    tone=ev["transform"].split(",scale=",1)[1]
    vf=f"select=between(n\\,{lo}\\,{hi}),scale="+tone
    cmd=[str(a.ffmpeg),"-nostdin","-hide_banner","-loglevel","error","-threads","1","-i",str(a.video),
         "-map","0:v:0","-an","-sn","-dn","-filter_threads","1","-vf",vf,"-fps_mode","passthrough",
         "-c:v","mjpeg","-threads","1","-q:v","2","-map_metadata","-1","-n",str(extract/"Track_%04d.jpg")]
    subprocess.run(cmd,check=True,timeout=180)
    paths=dict(zip(range(lo,hi+1),sorted(extract.glob("Track_*.jpg")),strict=True))
    for row in (a0,a1,candidate):
        require(digest(paths[row["source_frame"]])==row["sha256"]==ev["photos"][row["name"]]["sha256"],
                "Exact scored endpoint")
    with closing(api.open_db(db)) as refs, closing(api.open_db(db0)) as queries:
        qids=api.database_records(queries)
        pool=list(views.values())
        anchor=short.direct_anchor(np,pc,api,train,camera,refs,queries,qids[a0["name"]][0],pool)
        require(anchor is not None and anchor[1]==a0["quality"] and
                np.allclose(anchor[0].matrix(),a0["w2c"],atol=1e-9,rtol=0),"Repeat independent anchor")
        m,q,inherited=hop(paths,i,j,a1["name"],anchor)
        require(m is not None and q==a1["quality"] and np.allclose(m.matrix(),a1["w2c"],atol=1e-9,rtol=0),
                "Repeat already qualified temporal midpoint")
        new,counts=restart(np,api,train,camera,refs,queries,qids[a1["name"]][0],pool,m,q,inherited)
    p,q,points=hop(paths,j,last,candidate["name"],new)
    accepted=list(old["accepted"])
    rejected=list(old["rejected"])
    if p is not None:
        accepted.append(dict(name=candidate["name"],**ev["photos"][candidate["name"]],
                         w2c=p.matrix().tolist(),quality=q,method="fixed-two-hop-reanchoring"))
        rejected.remove(candidate)
    require(len(accepted)+len(rejected)==24 and camera.params.tolist()==k and
            digest(a.video)==ev["video_sha256"],"Scope and calibration")
    write_stage(a.out/"report.json",status="PASS",stage="localize",script=digest(Path(__file__)),map=a.map_sha,
                prior=PRIOR,validation=a.validation_sha,evaluation=prior_module.EVAL,size=prior_module.SIZE,
                intrinsics=k,total=24,accepted=accepted,rejected=rejected,training_use=False,gpu=False,
                attempt=dict(hops=[abs(i-j),abs(j-last)],direction=direction,quality=q,anchoring=counts,
                             accepted=p is not None),intermediate_frames=len(paths)-3)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage",choices=("validate","localize"))
    required=("controls","short-controls","mapping","match","wheel","out")
    for name in (*required,"train-manifest","decoded","inventory","validation","evaluation","prior","direct","video","ffmpeg"):
        cli.add_argument("--"+name,type=Path,required=name in required)
    for name in ("map-sha","inventory-sha","validation-sha"):
        cli.add_argument("--"+name,required=name=="map-sha")
    main(cli.parse_args())
