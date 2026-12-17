"""Fuse independent target features and transported map IDs before frozen PnP."""
import argparse
from contextlib import closing
import json
import os
from pathlib import Path
import signal

import living671resume as resume
from living671resume import digest, receipt, require, write_stage

RESUME = "5a13ec3db70299cd7f31b6cb13af798aaff71db5c790beede26521db93536d33"
PHASE671 = "d5681b8e71ae28d679a7328605b822c86a546514c5cb525b6181a7b7abf3b6e2"
COMPAT = "7df2c42314d95d2744f9f3d5c200facb055fc5637102237ad1fde375fa6aefc8"
INVENTORY = "c218e72949a4aa2c1b1ed9047beea9574f0057ef1bdc439bc28aed0dd9f8c081"
REQUIRED = 4
MIN_ARM = 5
MIN_COMPLEMENTARY = 1


def flow(cv,np,images,anchor):
    """Transport independently anchored features, with no target-pose fit."""
    _,_,uv,xyz,ids,_=anchor
    co=np.asarray(uv*.5-.5,dtype=np.float32)
    first=next(images)
    options=dict(winSize=(41,41),maxLevel=3,criteria=(3,30,.01))
    for target in images:
        if len(co)<MIN_ARM:
            return np.empty((0,2)),np.empty((0,3)),np.empty((0,),dtype=np.uint64)
        require(first.shape==target.shape==(1080,1920),"Transport image dimensions")
        forward,status,_=cv.calcOpticalFlowPyrLK(first,target,co.reshape(-1,1,2),None,**options)
        require(forward is not None and status is not None,"Forward track")
        p=forward[:,0,:]
        valid=(status[:,0]!=0)&np.isfinite(p).all(axis=1)
        valid&=(p[:,0]>=2)&(p[:,0]<1918)&(p[:,1]>=2)&(p[:,1]<1078)
        p,co,xyz,ids=p[valid],co[valid],xyz[valid],ids[valid]
        if len(p):
            reverse,status,_=cv.calcOpticalFlowPyrLK(target,first,p.reshape(-1,1,2),None,**options)
            require(reverse is not None and status is not None,"Backward track")
            error=np.linalg.norm(reverse[:,0,:]-co,axis=1)
            keep=(status[:,0]!=0)&np.isfinite(error)&(error<=.75)
            p,xyz,ids=p[keep],xyz[keep],ids[keep]
        _,keep=np.unique(np.rint(p).astype(int),axis=0,return_index=True)
        keep.sort()
        co,xyz,ids,first=p[keep],xyz[keep],ids[keep],target
    return (co.astype(float)+.5)*2,xyz,ids


def observed(np,api,hist,train,refs,target_db,qid,pool):
    if resume.count(target_db,qid)==0:
        return np.empty((0,2)),np.empty((0,3)),np.empty((0,),dtype=np.uint64)
    desc=api.table_array(target_db,"descriptors",qid,np.uint8,{128})
    xy=api.table_array(target_db,"keypoints",qid,np.float32,{2,4,6})[:,:2]
    hypotheses,_=hist.correspondences(api,refs,desc,pool)
    _,_,points=hypotheses[-1]
    require(hypotheses[-1][0] is None,"Global two-reference descriptor consensus")
    ids=np.asarray([p for _,p in points],dtype=np.uint64)
    uv=np.asarray([xy[i] for i,_ in points],dtype=float).reshape(-1,2)
    xyz=np.asarray([train.points3D[int(p)].xyz for p in ids],dtype=float).reshape(-1,3)
    return uv,xyz,ids


def fit_union(np,pc,api,short,camera,descriptor,tracked):
    uv,xyz,ids=(np.concatenate((direct,temporal)) for direct,temporal in zip(descriptor,tracked,strict=True))
    cells=np.rint(uv*.5-.5).astype(int)
    keep=[]
    seen_points,seen_cells=set(),set()
    for i,(point,cell) in enumerate(zip(ids.tolist(),map(tuple,cells),strict=True)):
        if point not in seen_points and cell not in seen_cells:
            keep.append(i)
            seen_points.add(point)
            seen_cells.add(cell)
    direct=np.asarray(keep,dtype=int)<len(descriptor[0])
    uv,xyz=uv[keep],xyz[keep]
    proof=dict(descriptor_candidates=len(descriptor[0]),tracked_candidates=len(tracked[0]),
               descriptor_unique=int(direct.sum()),tracked_unique=int((~direct).sum()))
    # Base acceptance and residual evaluation are unchanged. The input union
    # and its deduplication never consult a target estimate.
    pose,quality=api.localize(camera,uv,xyz)
    proof["quality"]=quality
    if pose is None:
        return None,None,proof
    mask=short.inliers(np,pc,api,camera,pose,quality,uv,xyz)
    proof["descriptor_inliers"]=int(direct[mask].sum())
    proof["tracked_inliers"]=int((~direct[mask]).sum())
    if min(proof["descriptor_inliers"],proof["tracked_inliers"])<MIN_ARM:
        return None,None,proof
    first=api.localize(camera,*descriptor[:2])
    second=api.localize(camera,*tracked[:2])
    proof["descriptor_only"]=dict(passed=first[0] is not None,quality=first[1])
    proof["transport_only"]=dict(passed=second[0] is not None,quality=second[1])
    proof["complementary"]=first[0] is None and second[0] is None
    return pose,(uv[mask],xyz[mask]),proof


def main(a):
    os.umask(0o077)
    signal.alarm(900)
    original=resume.original
    shared=original.shared
    short=shared.short
    hist=short.previous
    require(all(os.environ.get(k)=="1" for k in hist.THREADS),"CPU thread limits")
    for module,pin in ((resume,RESUME),(original,resume.ORIGINAL),(shared,original.SHARED),
                       (short,shared.SHORT),(hist,short.SOURCE),(hist.base,hist.BASE)):
        require(digest(Path(module.__file__))==pin,"Frozen source chain")
    hist.base.authenticate_pycolmap(a.wheel)
    import cv2 as cv
    import numpy as np
    import pycolmap as pc
    from PIL import Image
    import localize_phase326_room_dev as api
    for k in hist.THREADS:
        os.environ[k]="1"
    cv.setNumThreads(0)
    cv.ocl.setUseOpenCL(False)
    require(digest(Path(api.__file__))==hist.LOCAL and cv.getNumThreads()==1 and not cv.ocl.useOpenCL() and
            cv.__version__=="5.0.0" and pc.__version__=="3.13.0" and not pc.has_cuda,"Frozen CPU runtimes")
    pc.set_random_seed(326)
    map_args=argparse.Namespace(**vars(a))
    map_args.stage="validate"
    map_args.evaluation=map_args.validation=None
    model,db,_,_,_=hist.freeze(map_args)
    train_receipt=receipt(a.training,resume.CONTROL)
    compat=receipt(a.compat,COMPAT)
    require(train_receipt["approved"] and train_receipt["script"]==resume.ORIGINAL and
            compat["approved"] and compat["script"]==RESUME and compat["original_training"]==resume.CONTROL and
            compat["map"]==train_receipt["map"]==a.map_sha and compat["evaluation"] is None and
            train_receipt["evaluation"] is None,"Exact prior train qualification")
    k=receipt(a.controls,short.CONTROLS)["intrinsics"]
    train=pc.Reconstruction(str(model))
    require(train.num_reg_images()==250 and train.cameras[1].params.tolist()==k,"Exact map and calibration")
    camera=pc.Camera(model="PINHOLE",width=3840,height=2160,params=k)
    views={x.name:x for x in train.images.values()}
    hist.limit(a.out.parent)
    a.out.mkdir(mode=0o700)
    training=a.stage=="validate"
    if training:
        require(all(getattr(a,key) is None for key in ("evaluation","video","ffmpeg","prior","staged","checkpoint","direct","validation")),
                "Train-only gate")
        require(digest(a.inventory)==INVENTORY and digest(a.train_manifest)==short.TRAIN_MANIFEST,
                "Frozen train images and timeline")
        inventory=json.loads(a.inventory.read_bytes())
        for name,pin in inventory.items():
            x=a.training/name
            require(not x.is_symlink() and digest(x)==pin,"Exact train artifact fingerprint")
        photos=json.loads(a.train_manifest.read_bytes())["photos"]
        selected={name:photos[name] for name in (f"LivingRoom_{i:04d}.jpg" for i in short.CONTROL_IDS)}
        source_to_name={r["source_frame"]:n for n,r in photos.items()}
        folder=a.training
        prefix="Train"
        extent=float(np.linalg.norm(np.ptp([v.projection_center() for v in views.values()],axis=0)))
        target_db=db
    else:
        gate=receipt(a.validation,a.validation_sha)
        require(gate["stage"]=="validate" and gate["script"]==digest(Path(__file__)) and gate["map"]==a.map_sha and
                gate["prior_training"]==COMPAT and gate["evaluation"] is None and gate["approved"] and
                gate["accepted"]>=REQUIRED and gate["complementary"]>=MIN_COMPLEMENTARY,"Exact fusion preflight")
        old=receipt(a.prior,PHASE671)
        ev=receipt(a.evaluation,hist.EVAL)
        direct=receipt(a.direct,short.DIRECT)
        require(old["map"]==a.map_sha and old["script"]==RESUME and old["validation"]==COMPAT and
                old["evaluation"]==hist.EVAL and len(old["accepted"])==4 and len(old["rejected"])==20 and
                ev["eval_only"] and not ev["training_use"] and ev["size"]==hist.SIZE and
                digest(a.video)==ev["video_sha256"] and digest(a.ffmpeg)==ev["ffmpeg"] and
                direct["evaluation"]==hist.EVAL and direct["map"]==a.map_sha,"Sealed heldout provenance")
        target_db=a.direct/"evaluation.db"
        require(digest(target_db)==direct["eval_db"],"Exact immutable target observations")
        resume.cached_inputs(a,ev)
        selected={r["name"]:r for r in old["rejected"]}
        folder=a.staged
        prefix="Track"
    last_native=5711 if training else 508
    frames=sorted({i for r in selected.values() for i in range(max(0,r["source_frame"]-10),
                                                               min(last_native,r["source_frame"]+10)+1)})
    paths=dict(zip(frames,sorted((folder/"tracking-only").glob(prefix+"_*.jpg")),strict=True))
    for name,row in selected.items():
        require(digest(paths[row["source_frame"]])==row["sha256"],"Exact fixed target JPEG")
        if not training:
            require(ev["photos"][name]["sha256"]==row["sha256"] and
                    ev["photos"][name]["source_frame"]==row["source_frame"],"Frozen holdout identity")

    def pixels(path):
        with Image.open(path) as image:
            require(image.size==(3840,2160),"Native transport input")
            return np.asarray(image.convert("L").resize((1920,1080),Image.Resampling.LANCZOS))

    trials,recovered=[],[]
    with closing(api.open_db(db)) as refs, closing(api.open_db(target_db)) as targets, \
            closing(api.open_db(folder/"anchors.db")) as native, closing(api.open_db(folder/"contrast.db")) as clahe:
        t_ids=api.database_records(targets)
        n_ids=api.database_records(native)
        c_ids=api.database_records(clahe)
        anchor_files={paths[r["source_frame"]+offset].name for r in selected.values() for offset in original.OFFSETS
                      if r["source_frame"]+offset in paths}
        require(set(n_ids)==anchor_files and set(c_ids)=={Path(n).stem+".png" for n in anchor_files},
                "Exact frozen auxiliary banks")
        for name,row in selected.items():
            hist.limit(a.out)
            t=row["source_frame"]
            trial=dict(target=name,passed=False,attempts=[])
            trials.append(trial)
            bank={}
            for off in original.OFFSETS:
                index=t+off
                if index not in paths:
                    continue
                excluded={name,source_to_name.get(index)} if training else set()
                key=tuple(sorted(n for n in excluded if n is not None and n in views))
                pool=[v for n,v in views.items() if n not in excluded]
                file=paths[index]
                for variant,connection,ids,aux_name in (
                    ("native",native,n_ids,file.name),("clahe",clahe,c_ids,file.stem+".png")
                ):
                    attempt=dict(offset=off,variant=variant)
                    trial["attempts"].append(attempt)
                    qid=ids[aux_name][0]
                    if resume.count(connection,qid)==0:
                        attempt["reason"]="no_direct_anchor_empty_features"
                        continue
                    anchor=short.direct_anchor(np,pc,api,train,camera,refs,connection,qid,pool)
                    if anchor is None:
                        attempt["reason"]="no_direct_anchor"
                        continue
                    attempt["anchor"]=anchor[1]
                    if key not in bank:
                        bank[key]=observed(np,api,hist,train,refs,targets,t_ids[name][0],pool)
                    step=1 if index<t else -1
                    transported=flow(cv,np,(pixels(paths[i]) for i in range(index,t+step,step)),anchor)
                    pose,points,proof=fit_union(np,pc,api,short,camera,bank[key],transported)
                    attempt.update(proof,pose=pose is not None)
                    if pose is not None:
                        trial["complementary"]=proof["complementary"]
                        if training:
                            trial["sanity"]=shared.audit_truth(np,views[name],pose,*points,k,extent)
                            trial["passed"]=trial["sanity"]["passed"]
                        else:
                            recovered.append(dict(name=name,**ev["photos"][name],quality=proof["quality"],
                                w2c=pose.matrix().tolist(),method="descriptor-transport-fusion",
                                anchor_offset=off,anchor_variant=variant,
                                descriptor_inliers=proof["descriptor_inliers"],transport_inliers=proof["tracked_inliers"],
                                complementary=proof["complementary"]))
                        break
                else:
                    continue
                break
            print(name,trial["passed"] if training else any(r["name"]==name for r in recovered),flush=True)
    require(camera.params.tolist()==k,"Frozen calibration")
    source=digest(Path(__file__))
    if training:
        count=sum(r["passed"] for r in trials)
        complementary=sum(r["passed"] and r.get("complementary",False) for r in trials)
        write_stage(a.out/"report.json",status="PASS",stage="validate",script=source,map=a.map_sha,evaluation=None,
                    total=12,accepted=count,required=REQUIRED,complementary=complementary,
                    minimum_complementary=MIN_COMPLEMENTARY,minimum_modality_inliers=MIN_ARM,
                    approved=count>=REQUIRED and complementary>=MIN_COMPLEMENTARY and
                    all(r.get("sanity",{"passed":True})["passed"] for r in trials),
                    prior_training=COMPAT,trials=trials,training_use=False,gpu=False)
    else:
        accepted=old["accepted"]+recovered
        names={row["name"] for row in recovered}
        rejected=[row for row in old["rejected"] if row["name"] not in names]
        require(len(accepted)+len(rejected)==24 and accepted[:4]==old["accepted"] and
                digest(a.video)==ev["video_sha256"],"Exact heldout partition and unchanged prior poses")
        write_stage(a.out/"report.json",status="PASS",stage="localize",script=source,map=a.map_sha,
                    evaluation=hist.EVAL,prior=PHASE671,validation=a.validation_sha,
                    size=hist.SIZE,intrinsics=k,total=24,accepted=accepted,rejected=rejected,trials=trials,
                    training_use=False,gpu=False)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("validate","localize"))
    required=("controls","training","compat","mapping","match","wheel","out")
    for name in (*required,"inventory","train-manifest","evaluation","validation","staged","checkpoint","prior",
                 "direct","video","ffmpeg"):
        p.add_argument("--"+name,type=Path,required=name in required)
    for name in ("map-sha","validation-sha"):
        p.add_argument("--"+name,required=name=="map-sha")
    main(p.parse_args())
