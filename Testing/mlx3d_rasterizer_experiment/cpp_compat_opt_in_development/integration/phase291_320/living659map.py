"""Phase 659. Pose-only evaluation of the independent movie against frozen training tracks."""
import argparse
from collections import defaultdict, Counter
from contextlib import closing
import json
import os
from pathlib import Path
import resource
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
    mapping=receipt(a.mapping,a.map_sha)
    matched=receipt(a.match,mapping["match"])
    for stage,r in [("mapfull",mapping),("exhaustive",matched)]:
        require(r["stage"]==stage and r["helper"]==TRAIN and r["prepared"]==PREP
                and (r["script"] if stage=="exhaustive" else r["full"])=="e5cac712f0e07409b710623cda4b25c2e1334a79559d6411076bf8fe3b339e5b"
                and r["sequential"]=="ae417cc9666acb7d7435c7dfe83aee76f0dde963d498b2d2a7213b549949c97f"
                and r["input"]=="fa609bbdf70d631584b6bc84aa31e437f82f206f3cc87ad31216527813aaa897"
                and r["test_reads"]==0 and not r["gpu"],"Train identity")
    require(mapping["script"]=="151216fa7458635fb87fed1c264cca948364cb18628bd2a68f4825a427130e20","Map reader")
    require(matched["retained"]==2063 and matched["additional"]==38692,"Pair count")
    model=a.mapping/"models"/str(mapping["chosen"])
    db=a.match/"training.db"
    require({p.name:digest(p) for p in model.iterdir() if p.is_file()}==mapping["files"],"Map")
    require(digest(db)==matched["database"]==mapping["database"],"Train database")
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


def correspondences(api,db,query,views,owners):
    # Exact mutual descriptor ratio matches only to observations of frozen points.
    votes=defaultdict(list)
    support=Counter()
    def visit(image):
        ref,points=api.triangulated(db,image)
        for q,t,d in api.descriptor_candidates(query,ref):
            point=int(points[t])
            votes[q,point].append(d)
            support[image.image_id]+=1
    ids=[i.image_id for i in views]
    lookup=dict(zip(ids,views))
    distributed=[ids[(2*j+1)*len(ids)//48] for j in range(24)]
    for i in distributed:
        visit(lookup[i])
    first=len(votes)
    # Expand through co-visibility of matched train tracks. Never match queries to each other.
    hits=Counter()
    for point in sorted({p for _,p in votes}):
        hits.update(owners[point])
    more=sorted((i for i in ids if i not in distributed and hits[i]>0),
                key=lambda i:(-hits[i],i))[:12]
    for i in more:
        visit(lookup[i])
    # Repeated independent camera support outranks one-off hits.
    ranking=sorted(votes,key=lambda k:(-len(votes[k]),min(votes[k]),*k))
    used_q,used_p=set(),set()
    matches=[]
    for q,p in ranking:
        if q not in used_q and p not in used_p:
            used_q.add(q)
            used_p.add(p)
            matches.append((q,p))
    return matches,dict(distributed=distributed,initial_votes=first,expanded=more,
                        expanded_votes=len(votes)-first,support=dict(support),
                        repeated_matches=sum(len(votes[k])>=2 for k in matches))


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
    require(pc.__version__=="3.13.0" and digest(Path(api.__file__))==LOCAL,"API")
    pc.set_random_seed(326)
    path,db,frozen,folder,files=freeze(a)
    limit(a.out.parent)
    a.out.mkdir(mode=0o700)
    train=pc.Reconstruction(str(path))
    require(train.num_cameras()==1 and train.num_reg_images()==frozen["mapped"]>=24
            and train.num_points3D()==frozen["points"],"Train map")
    original=next(iter(train.cameras.values()))
    require(original.model==pc.CameraModelId.PINHOLE and
            [original.width,original.height]==SIZE,"Shared native PINHOLE")
    k=np.array(original.params,copy=True)
    camera=pc.Camera(model="PINHOLE",width=SIZE[0],height=SIZE[1],params=k.tolist())
    dest=a.out/"evaluation.db"
    extract(pc,folder,sorted(files),camera,dest)
    accepted=[]
    rejected=[]
    owners=defaultdict(list)
    views=sorted(train.images.values(),key=lambda i:i.name)
    with closing(api.open_db(db)) as references,closing(api.open_db(dest)) as queries:
        train_ids=api.database_records(references)
        query_ids=api.database_records(queries)
        require(len(train_ids)==286 and sorted(query_ids)==sorted(files) and
                set(train_ids).isdisjoint(query_ids),"Image identity")
        for image in views:
            require(train_ids[image.name]==(image.image_id,image.camera_id),"Train IDs")
            for pt in image.points2D:
                if pt.has_point3D():
                    owners[pt.point3D_id].append(image.image_id)
        for name in sorted(files):
            limit(a.out)
            qid=query_ids[name][0]
            xy=api.table_array(queries,"keypoints",qid,np.float32,{2,4,6})[:,:2]
            desc=api.table_array(queries,"descriptors",qid,np.uint8,{128})
            require(len(xy)==len(desc),"Query descriptors")
            matches,selection=correspondences(api,references,desc,views,owners)
            pose,quality=api.localize(camera,np.asarray([xy[i] for i,_ in matches],float),
                       np.asarray([train.points3D[p].xyz for _,p in matches],float))
            require(np.array_equal(k,camera.params) and np.array_equal(k,original.params),"Calibration")
            row=dict(name=name,**files[name],quality=quality,selection=selection)
            if pose is None:
                rejected.append(row)
            else:
                w=np.asarray(pose.matrix())
                require(w.shape==(3,4) and np.isfinite(w).all() and
                        abs(np.linalg.det(w[:,:3])-1)<1e-7,"Transform")
                row["w2c"]=w.tolist()
                accepted.append(row)
            write_stage(a.out/(name+".json"),**row)
            print(name,pose is not None,quality,flush=True)
    require(freeze(a)==(path,db,frozen,folder,files),"Inputs drifted")
    limit(a.out)
    write_stage(a.out/"report.json",status="PASS",stage="localize",map=a.map_sha,
                evaluation=EVAL,script=digest(Path(__file__)),helper=LOCAL,base=BASE,
                train_db=frozen["database"],eval_db=digest(dest),wheel=base.WHEEL_SHA256,
                pc=pc.__version__,numpy=np.__version__,size=SIZE,intrinsics=k.tolist(),
                convention="COLMAP image corners at 0, pixel centers at .5; original training world to camera",
                accepted=accepted,rejected=rejected,total=len(files),training_use=False,gpu=False,
                elapsed=time.monotonic()-start,rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for name in ("mapping","match","evaluation","wheel","out"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--map-sha",required=True)
    main(p.parse_args())
