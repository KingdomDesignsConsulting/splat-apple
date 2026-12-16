"""Phase 668. Pose selection over bounded independent reference hypotheses.

Uses the same twelve registered-camera replay controls as Phase 664. The map
was built with those controls, so replay is an implementation check only.
The independent video is inaccessible in validate mode.
"""
import argparse
from collections import defaultdict, Counter
from contextlib import closing
import json
import os
from pathlib import Path
import resource
import math
import signal
import time
import shutil

import run_phase326_room_train_map as base
from run_phase326_room_train_map import digest, require, write_stage

TRAIN = "7e43a3e2cd3a9bb0cab7f1c5e622f143c4e82c912daa7ccb116cda24675411fa"
BASE = "c7c0c65a487db4ee629c3b55ba15b05ad0c4c2e65187dd10b6ffeab559c81338"
LOCAL = "f1fa35923d88398b61459102f6eb4d7217837fd2e491672e989739dbb5a6d8f9"
EVAL = "afa5339c36c6f56357a4d2f6ab9ea1f72b2e7b8b356a479e96b705c117193be7"
PREP = "af6dbee79b3580b3fb662d7d73b48f207c9f16922481e2b9639c82f0e42675a9"
THREADS = ("OPENBLAS_NUM_THREADS","VECLIB_MAXIMUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS")
SIZE = [3840,2160]


def limit(folder):
    require(shutil.disk_usage(folder).free >= 10<<30, "Disk")
    require(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss <= 13<<30, "RSS")


def receipt(folder,pin):
    path=folder/"report.json"
    require(digest(path)==pin,"Parent receipt")
    r=json.loads(path.read_bytes())
    require(r["status"]=="PASS","Parent incomplete")
    return r


def freeze(a):
    require(a.map_sha=="ebdb62308996d9784cce2e0ab497749a95109497b37734fb044236082992df14",
            "Exact training map required")
    mapping=receipt(a.mapping,a.map_sha)
    require(mapping["stage"]=="mapbridge" and not mapping["gpu"] and mapping["test_reads"]==0
            and mapping["script"]=="8b772a1eb035173bb0246567af0e388ae9e314f4fb2f88c18fea04ff92c6b78b"
            and mapping["matcher"]=="27113ebda16b31cb6f8cb14b209ac15370515ce796daf785aa6bea1afb93fe46"
            and mapping["helper"]=="d3e8776e7a1a3aad55e41089301a408dc14bcbddddf2e2978b80629c31daf31b"
            and mapping["export"]=="e9c9e020832c9ba115f2473e8c7a9ab65abefe5bae924d0304c5f2eb6e65a085",
            "Trim receipt")
    model=a.mapping/"originals"
    db=a.match/"training.db"
    require({p.name:digest(p) for p in model.iterdir() if p.is_file()}==mapping["trim_files"],"Trim files")
    matched=receipt(a.match,"edaa8208d6c3fe01e45545371fe590534fa2d6393213e7845715fa4b5bedca57")
    require(digest(db)==matched["database"]=="191dd0664f620dad231f158851db09dd1f27d2a7f7549419084aba4c3659149b",
            "Original training database")
    mapping=dict(mapping["trimmed"],database=matched["database"])
    require(mapping["eligible"]>79 and mapping["single_camera_tracks"]==0,"No expanded original support")
    if a.stage=="validate":
        require(a.evaluation is None and a.validation is None,"Training mode only")
        return model,db,mapping,None,None
    control=receipt(a.validation,a.validation_sha)
    require(control["stage"]=="validate" and control["approved"] and control["script"]==digest(Path(__file__))
            and control["map"]==a.map_sha and control["evaluation"] is None and control["total"]==12
            and len(control["accepted"])+len(control["rejected"])==12 and len(control["accepted"])>=8
            and all(x["sanity"]["passed"] for x in control["accepted"]),
            "Need accepted same-map training control")
    ev=receipt(a.evaluation,EVAL)
    folder=a.evaluation/"eval-only"
    require(ev["eval_only"] and not ev["training_use"] and ev["size"]==SIZE,"Eval isolation")
    files=ev["photos"]
    require(sorted(files)==sorted(x.name for x in folder.iterdir())==
            [f"Eval_{i:04d}.jpg" for i in range(1,25)],"Camera set")
    for j,name in enumerate(sorted(files)):
        require(digest(folder/name)==files[name]["sha256"] and
                files[name]["source_frame"]==(2*j+1)*509//48,"Frame")
    return model,db,mapping,folder,files


def extract(pc,folder,names,camera,dest):
    options=pc.FeatureExtractionOptions(max_image_size=1600,num_threads=1,use_gpu=False)
    options.sift.max_num_features=4096
    reader=pc.ImageReaderOptions(camera_model="PINHOLE",
              camera_params=",".join(format(v,".17g") for v in camera.params))
    pc.extract_features(str(dest),str(folder),image_names=names,camera_mode=pc.CameraMode.SINGLE,
             camera_model="PINHOLE",reader_options=reader,extraction_options=options,device=pc.Device.cpu)


def correspondences(api,db,query,views):
    """Retrieve by repeated exact descriptor matches, never by pose, timestamp or query tracks."""
    ids={image.image_id for image in views}
    require(len(ids)==len(views)>=24,"Unique references")
    # Each camera casts at most one vote per query feature. Distances are squared L2.
    votes=defaultdict(dict)
    sizes={}
    for image in views:
        i=image.image_id
        ref,points=api.triangulated(db,image)
        sizes[i]=len(ref)
        for q,t,d in api.descriptor_candidates(query,ref):
            votes[q,int(points[t])][i]=d

    def consensus(pool):
        subset={k:[d for i,d in part.items() if i in pool] for k,part in votes.items()}
        alternatives=defaultdict(dict)
        for (q,p),distances in subset.items():
            if distances:
                alternatives[q][p]=min(distances)
        def distinct(k):
            q,p=k
            if len(subset[k])<2:
                return False
            closest=min((d for point,d in alternatives[q].items() if point!=p),default=math.inf)
            return min(subset[k])<.64*closest
        ranking=sorted(filter(distinct,subset),key=lambda k:(-len(subset[k]),min(subset[k]),*k))
        used_q,used_p=set(),set()
        matches=[]
        for q,p in ranking:
            if q not in used_q and p not in used_p:
                used_q.add(q)
                used_p.add(p)
                matches.append((q,p))
        return matches

    anchors=consensus(ids)
    support=Counter(i for pair in anchors for i in votes[pair])
    # Temper bias toward dense reference images, with a floor for sparse references.
    def score(i):
        return support[i]/math.sqrt(max(sizes[i],100))
    seeds=sorted(ids,key=lambda i:(-score(i),-support[i],i))[:3]
    candidates=[]
    for seed in seeds:
        joint=Counter(i for pair in anchors if seed in votes[pair] for i in votes[pair] if i!=seed)
        more=sorted(joint,key=lambda i:(-joint[i],-score(i),i))[:12]
        candidates.append((seed,more,consensus({seed,*more})))
    candidates.append((None,[],anchors))
    return candidates,dict(searched=len(ids),initial_votes=len(votes),retrieval_pairs=len(anchors))


def choose_pose(np,api,train,camera,xy,candidates):
    """Keep an accepted baseline pose. Otherwise rank accepted alternate estimates."""
    evaluated=[]
    seen=set()
    for index,(seed,neighbors,pairs) in enumerate(candidates):
        ordered=tuple(pairs)
        if ordered in seen:
            continue
        seen.add(ordered)
        uv=np.asarray([xy[q] for q,_ in pairs],float)
        xyz=np.asarray([train.points3D[p].xyz for _,p in pairs],float)
        pose,quality=api.localize(camera,uv,xyz)
        evaluated.append((index,pose,quality,pairs,uv,xyz,seed,neighbors))
        if index==0 and pose is not None:
            break
    accepted=[i for i in evaluated if i[1] is not None]
    if accepted:
        selected=min(accepted,key=lambda i:(-i[2]["inliers"],i[2]["p95_error_px"],i[0]))
    else:
        selected=evaluated[0]
    index,pose,quality,pairs,uv,xyz,_,_=selected
    proof=dict(selected=index,hypotheses=[
        dict(index=i,seed=seed,neighbors=neighbors,accepted=p is not None,quality=q)
        for i,p,q,_,_,_,seed,neighbors in evaluated])
    return pose,quality,pairs,uv,xyz,proof


def sanity(np,pc,api,view,matches,xy,xyz,camera,pose,quality,diameter):
    # Repeat the estimator with the fixed seed to audit the original inlier mask,
    # never to seek a different pose. A mismatch invalidates the control.
    opts=pc.AbsolutePoseEstimationOptions()
    opts.ransac.max_error=api.MAX_ERROR
    opts.ransac.random_seed=api.SEED
    before=camera.params.copy()
    fit=pc.estimate_and_refine_absolute_pose(xy,xyz,camera,opts,pc.AbsolutePoseRefinementOptions())
    require(fit is not None and np.allclose(fit["cam_from_world"].matrix(),pose.matrix(),rtol=0,atol=1e-9)
            and np.array_equal(camera.params,before),"PnP repeat")
    inliers=np.flatnonzero(fit["inlier_mask"])
    require(len(inliers)==quality["inliers"],"Inlier count")
    exact=sum(view.points2D[matches[k][0]].point3D_id==matches[k][1] for k in inliers)
    rotation=pose.matrix()[:,:3]
    delta=rotation@view.cam_from_world().matrix()[:,:3].T
    deg=float(np.degrees(np.arccos(np.clip((np.trace(delta)-1)/2,-1,1))))
    center=-rotation.T@pose.matrix()[:,3]
    offset=float(np.linalg.norm(center-view.projection_center())/diameter)
    return dict(exact_inliers=int(exact),precision=float(exact/len(inliers)),degree_error=deg,
                relative_center_error=offset,passed=bool(exact>=.9*len(inliers) and deg<=2 and offset<=.01))


def main(a):
    start=time.monotonic()
    os.umask(0o077)
    signal.alarm(1000)
    require(all(os.environ.get(k)=="1" for k in THREADS),"Single CPU thread")
    require(digest(Path(base.__file__))==BASE and
            digest(Path(__file__).with_name("localize_phase326_room_dev.py"))==LOCAL,"Helpers")
    base.authenticate_pycolmap(a.wheel)
    import numpy as np
    import pycolmap as pc
    import localize_phase326_room_dev as api
    # The historical module sets three environment variables on import.
    for k in THREADS:
        os.environ[k]="1"
    require(pc.__version__=="3.13.0" and not pc.has_cuda and digest(Path(api.__file__))==LOCAL,"API")
    pc.set_random_seed(326)
    path,db,frozen,folder,files=freeze(a)
    limit(a.out.parent)
    a.out.mkdir(mode=0o700)
    train=pc.Reconstruction(str(path))
    require(train.num_cameras() in (1,2) and train.num_reg_images()==frozen["mapped"]>=24
            and train.num_points3D()==frozen["points"],"Train map")
    require({image.camera_id for image in train.images.values()}=={1},"Only original camera")
    original=train.cameras[1]
    require(original.params.tolist()==[3167.0783832398283,3155.8940711992773,1920.0,1080.0],"Frozen originals lens")
    require(original.model==pc.CameraModelId.PINHOLE and
            [original.width,original.height]==SIZE,"Shared native PINHOLE")
    k=np.array(original.params,copy=True)
    camera=pc.Camera(model="PINHOLE",width=SIZE[0],height=SIZE[1],params=k.tolist())
    valid=a.stage=="validate"
    dest=db if valid else a.out/"evaluation.db"
    if not valid:
        extract(pc,folder,sorted(files),camera,dest)
    accepted=[]
    rejected=[]
    views=sorted(train.images.values(),key=lambda i:i.name)
    if valid:
        require(len(views)>=25,"Mapped reference count")
        controls=[views[(2*j+1)*len(views)//24] for j in range(12)]
        hold={i.name:i for i in controls}
        require(list(hold)==[f"LivingRoom_{i:04d}.jpg" for i in
                (11,32,53,73,94,115,137,158,185,205,226,256)],"Training control identity")
        candidates={name:{} for name in hold}
        diameter=float(np.linalg.norm(np.ptp([v.projection_center() for v in views],axis=0)))
        require(diameter>0,"Extent")
    else:
        candidates=files
    with closing(api.open_db(db)) as references,closing(api.open_db(dest)) as queries:
        train_ids=api.database_records(references)
        query_ids=api.database_records(queries)
        require(len(train_ids)==286 and (query_ids==train_ids if valid else
                sorted(query_ids)==sorted(files) and set(train_ids).isdisjoint(query_ids)),"Image identity")
        for image in views:
            require(train_ids[image.name]==(image.image_id,image.camera_id),"Train IDs")
        for name in sorted(candidates):
            limit(a.out)
            qid=query_ids[name][0]
            xy=api.table_array(queries,"keypoints",qid,np.float32,{2,4,6})[:,:2]
            desc=api.table_array(queries,"descriptors",qid,np.uint8,{128})
            require(len(xy)==len(desc),"Query descriptors")
            pool=[v for v in views if not valid or v.image_id!=qid]
            hypotheses,selection=correspondences(api,references,desc,pool)
            if valid:
                require(len(pool)==len(views)-1 and
                        all(qid!=seed and qid not in more for seed,more,_ in hypotheses),"Self-match")
            pose,quality,matches,uv,xyz,proof=choose_pose(np,api,train,camera,xy,hypotheses)
            selection.update(proof)
            require(np.array_equal(k,camera.params) and np.array_equal(k,original.params),"Calibration")
            row=dict(name=name,**candidates[name],quality=quality,selection=selection)
            if pose is None:
                rejected.append(row)
            else:
                w=np.asarray(pose.matrix())
                require(w.shape==(3,4) and np.isfinite(w).all() and
                        abs(np.linalg.det(w[:,:3])-1)<1e-7,"Transform")
                row["w2c"]=w.tolist()
                if valid:
                    row["sanity"]=sanity(np,pc,api,hold[name],matches,uv,xyz,camera,pose,quality,diameter)
                accepted.append(row)
            write_stage(a.out/(name+".json"),**row)
            print(name,pose is not None,quality,flush=True)
    require(freeze(a)==(path,db,frozen,folder,files),"Inputs drifted")
    limit(a.out)
    write_stage(a.out/"report.json",status="PASS",stage=a.stage,map=a.map_sha,
                approved=(len(accepted)>=8 and all(r["sanity"]["passed"] for r in accepted)) if valid else None,
                validation=a.validation_sha,retrieval="all-mutual-three-seeds-plus-up-to-12-covisible-and-global",
                controls_required=8,reference_vote_minimum=2,
                evaluation=None if valid else EVAL,script=digest(Path(__file__)),helper=LOCAL,base=BASE,
                train_db=frozen["database"],eval_db=None if valid else digest(dest),wheel=base.WHEEL_SHA256,
                pc=pc.__version__,numpy=np.__version__,size=SIZE,intrinsics=k.tolist(),
                convention="COLMAP image corners at 0, pixel centers at .5; original training world to camera",
                accepted=accepted,rejected=rejected,total=len(candidates),training_use=False,gpu=False,
                elapsed=time.monotonic()-start,rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=["validate","localize"])
    p.add_argument("--validation",type=Path)
    p.add_argument("--validation-sha")
    p.add_argument("--evaluation",type=Path)
    for name in ("mapping","match","wheel","out"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--map-sha",required=True)
    main(p.parse_args())
