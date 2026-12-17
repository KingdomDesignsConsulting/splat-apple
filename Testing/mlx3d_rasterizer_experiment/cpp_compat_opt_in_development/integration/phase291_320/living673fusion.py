"""Frozen bridge-atlas target observations fused with independent short transport."""
import argparse
from contextlib import closing
import json
import os
from pathlib import Path
import signal

import living672bridge as bridge
import living672fusion as fusion
from living672fusion import (
    resume, digest, receipt, require, write_stage, RESUME, PHASE671, COMPAT, INVENTORY,
    REQUIRED, MIN_ARM, MIN_COMPLEMENTARY,
)

FUSION_CONTROL = "eaa26eeadee55fa192672d14f78f32b1af98ffa8ae629e804700349e1be8fe9c"
FUSION = "368aa04a2becc337a8a914f84325ef073183b907acaa17538dd05b5860c2b1ee"
BRIDGE = "ab8428688a55193d032927435caa3c22e1bc7c821d947c737f2aa3be813fb7b0"
BRIDGE_CONTROL = "a9204f93fedae5cf978e19bc4b7cbdf93017f6e0ad909c5fd2a575400727a616"
BRIDGE_RESULT = "cca5bcb9bcaaba1a146b9375a2472cd720f9a465978ed59543548d494bda7c3b"


def observed(np,api,bridge,train,target_db,qid,atlas,support,exclude):
    if resume.count(target_db,qid)==0:
        return (np.empty((0,2)),np.empty((0,3)),np.empty((0,),dtype=np.uint64)),np.empty((0,),dtype=bool)
    d=api.table_array(target_db,"descriptors",qid,np.uint8,{128})
    xy=api.table_array(target_db,"keypoints",qid,np.float32,{2,4,6})[:,:2]
    groups,mixed,_=bridge.bridge_hypotheses(api,d,atlas,support,exclude)
    seed,_,pairs=groups[-1]
    require(seed is None,"Fixed global bridge hypothesis")
    ids=np.asarray([p for _,p in pairs],dtype=np.uint64)
    uv=np.asarray([xy[q] for q,_ in pairs],dtype=float).reshape(-1,2)
    xyz=np.asarray([train.points3D[int(p)].xyz for p in ids],dtype=float).reshape(-1,3)
    flags=np.asarray([pair in mixed[-1] for pair in pairs],dtype=bool)
    return (uv,xyz,ids),flags



def without_training_source(atlas,support,raw_index):
    # Keep the frozen atlas shape while disabling the exact same training video
    # frame's descriptors. Original source support is removed as well.
    identities={i:b for i,b in atlas.items() if b[2]==raw_index} if raw_index is not None else {}
    originals={i for i,b in identities.items() if b[1]}
    filtered=atlas.copy()
    for i,b in identities.items():
        filtered[i]=(*b[:3],b[3][:0],b[4][:0])
    eligible={p:v-originals for p,v in support.items()} if originals else support
    return filtered,eligible,dict(excluded_source_bridges=len(identities)-len(originals),
                                  excluded_source_originals=len(originals))


def bridge_anchor(np,pc,api,short,train,camera,connection,qid,atlas,support,target,exclusions):
    bank,flags=observed(np,api,bridge,train,connection,qid,atlas,support,target)
    uv,xyz,ids=bank
    pose,quality=api.localize(camera,uv,xyz)
    audit=dict(excluded_target=target is not None,**exclusions,quality=quality,
               bridge_required_candidates=int(flags.sum()))
    if pose is None:
        return None,audit
    mask=short.inliers(np,pc,api,camera,pose,quality,uv,xyz)
    audit["bridge_required_inliers"]=int(flags[mask].sum())
    if audit["bridge_required_inliers"]<1:
        return None,audit
    return (pose,quality,uv[mask],xyz[mask],ids[mask],audit),audit


def fit_union(np,pc,api,short,camera,descriptor,bridge_flags,tracked):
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
    mixed=np.concatenate((bridge_flags,np.zeros(len(tracked[0]),dtype=bool)))[keep]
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
    proof["bridge_required_inliers"]=int(mixed[mask].sum())
    if min(proof["descriptor_inliers"],proof["tracked_inliers"])<MIN_ARM:
        return None,None,proof
    first=api.localize(camera,*descriptor[:2])
    second=api.localize(camera,*tracked[:2])
    proof["descriptor_only"]=dict(passed=first[0] is not None,quality=first[1])
    proof["transport_only"]=dict(passed=second[0] is not None,quality=second[1])
    proof["complementary"]=first[0] is None and second[0] is None and proof["bridge_required_inliers"]>=1
    return pose,(uv[mask],xyz[mask]),proof


def main(a):
    os.umask(0o077)
    signal.alarm(900)
    original=resume.original
    shared=original.shared
    short=shared.short
    hist=short.previous
    require(all(os.environ.get(k)=="1" for k in hist.THREADS),"CPU thread limits")
    for module,pin in ((fusion,FUSION),(bridge,BRIDGE),(resume,RESUME),(original,resume.ORIGINAL),(shared,original.SHARED),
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
    qualified=receipt(a.bridge_controls,BRIDGE_CONTROL)
    require(qualified["approved"] and qualified["stage"]=="validate" and
            qualified["script"]==BRIDGE and qualified["map"]==a.map_sha and qualified["evaluation"] is None and
            len(qualified["accepted"])>=bridge.MIN_CONTROLS and qualified["mixed_gain"]>=1,
            "Exact original bridge-atlas qualification")
    last_fusion=receipt(a.fusion_controls,FUSION_CONTROL)
    require(last_fusion["script"]==FUSION and last_fusion["stage"]=="validate" and
            last_fusion["map"]==a.map_sha and last_fusion["evaluation"] is None and
            last_fusion["accepted"]==6 and last_fusion["complementary"]==0,"Exact Phase 672 control outcome")
    prior_controls={r["target"] for r in last_fusion["trials"] if r["passed"]}
    k=receipt(a.controls,short.CONTROLS)["intrinsics"]
    train=pc.Reconstruction(str(model))
    require(train.num_reg_images()==250 and train.cameras[1].params.tolist()==k,"Exact map and calibration")
    camera=pc.Camera(model="PINHOLE",width=3840,height=2160,params=k)
    views={x.name:x for x in train.images.values()}
    atlas,landmark_support,atlas_proof=bridge.atlas(np,pc,api,a,train,db)
    hist.limit(a.out.parent)
    a.out.mkdir(mode=0o700)
    training=a.stage=="validate"
    if training:
        require(all(getattr(a,key) is None for key in ("evaluation","video","ffmpeg","prior","prior_bridge","staged","checkpoint","direct","validation")),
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
                gate["prior_training"]==COMPAT and gate["bridge_controls"]==BRIDGE_CONTROL and gate["fusion_controls"]==FUSION_CONTROL and gate["evaluation"] is None and gate["approved"] and
                gate["accepted"]>=REQUIRED and gate["complementary"]>=MIN_COMPLEMENTARY,"Exact fusion preflight")
        old=receipt(a.prior,PHASE671)
        prior_bridge=receipt(a.prior_bridge,BRIDGE_RESULT)
        require(prior_bridge["script"]==BRIDGE and prior_bridge["validation"]==BRIDGE_CONTROL and
                prior_bridge["map"]==a.map_sha and prior_bridge["evaluation"]==hist.EVAL and
                prior_bridge["accepted"]==old["accepted"] and
                {r["name"] for r in prior_bridge["rejected"]}=={r["name"] for r in old["rejected"]},
                "Keep authorized four-view partition and no Phase 672 promotions")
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
            if training:
                trial["previously_accepted"]=name in prior_controls
            trials.append(trial)
            target_cache={}
            target_id=views[name].image_id if training else None
            for off in original.OFFSETS:
                index=t+off
                if index not in paths:
                    continue
                excluded={name,source_to_name.get(index)} if training else set()
                pool=[v for n,v in views.items() if n not in excluded]
                raw_key=index if training else None
                routed,routed_support,exclusions=without_training_source(atlas,landmark_support,raw_key)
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
                        anchor,proof=bridge_anchor(np,pc,api,short,train,camera,connection,qid,routed,routed_support,
                            target_id,exclusions)
                        attempt["bridge_anchor"]=proof
                        if anchor is None:
                            attempt["reason"]="no_direct_or_bridge_anchor"
                            continue
                        attempt["anchor_source"]="bridge"
                    else:
                        attempt["anchor_source"]="original"
                    attempt["anchor"]=anchor[1]
                    if raw_key not in target_cache:
                        target_cache[raw_key]=observed(np,api,bridge,train,targets,t_ids[name][0],routed,
                                                       routed_support,target_id)
                    bank,mixed=target_cache[raw_key]
                    attempt["target_exclusions"]=dict(excluded_target=target_id is not None,**exclusions)
                    step=1 if index<t else -1
                    transported=fusion.flow(cv,np,(pixels(paths[i]) for i in range(index,t+step,step)),anchor)
                    pose,points,proof=fit_union(np,pc,api,short,camera,bank,mixed,transported)
                    attempt.update(proof,pose=pose is not None)
                    if pose is not None:
                        trial["complementary"]=proof["complementary"]
                        if training:
                            trial["sanity"]=shared.audit_truth(np,views[name],pose,*points,k,extent)
                            trial["passed"]=trial["sanity"]["passed"]
                        else:
                            recovered.append(dict(name=name,**ev["photos"][name],quality=proof["quality"],
                                w2c=pose.matrix().tolist(),method="bridge-descriptor-transport-fusion",
                                anchor_offset=off,anchor_variant=variant,anchor_source=attempt["anchor_source"],
                                descriptor_inliers=proof["descriptor_inliers"],transport_inliers=proof["tracked_inliers"],
                                bridge_required_inliers=proof["bridge_required_inliers"],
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
        complementary=sum(r["passed"] and r.get("complementary",False) and not r["previously_accepted"]
                          for r in trials)
        write_stage(a.out/"report.json",status="PASS",stage="validate",script=source,map=a.map_sha,evaluation=None,
                    total=12,accepted=count,required=REQUIRED,complementary=complementary,
                    minimum_complementary=MIN_COMPLEMENTARY,minimum_modality_inliers=MIN_ARM,
                    approved=count>=REQUIRED and complementary>=MIN_COMPLEMENTARY and
                    all(r.get("sanity",{"passed":True})["passed"] for r in trials),
                    prior_training=COMPAT,bridge_controls=BRIDGE_CONTROL,fusion_controls=FUSION_CONTROL,atlas=atlas_proof,
                    trials=trials,training_use=False,gpu=False)
    else:
        accepted=old["accepted"]+recovered
        names={row["name"] for row in recovered}
        rejected=[row for row in old["rejected"] if row["name"] not in names]
        require(len(accepted)+len(rejected)==24 and accepted[:4]==old["accepted"] and
                digest(a.video)==ev["video_sha256"],"Exact heldout partition and unchanged prior poses")
        write_stage(a.out/"report.json",status="PASS",stage="localize",script=source,map=a.map_sha,
                    evaluation=hist.EVAL,prior=PHASE671,validation=a.validation_sha,
                    size=hist.SIZE,intrinsics=k,total=24,accepted=accepted,rejected=rejected,trials=trials,
                    prior_bridge=BRIDGE_RESULT,atlas=atlas_proof,
                    training_use=False,gpu=False)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("validate","localize"))
    required=("controls","training","compat","bridge-controls","fusion-controls","bridge","timeline","mapping","match","wheel","out")
    for name in (*required,"inventory","train-manifest","evaluation","validation","staged","checkpoint","prior",
                 "direct","video","ffmpeg","prior-bridge"):
        p.add_argument("--"+name,type=Path,required=name in required)
    for name in ("map-sha","validation-sha"):
        p.add_argument("--"+name,required=name=="map-sha")
    main(p.parse_args())
