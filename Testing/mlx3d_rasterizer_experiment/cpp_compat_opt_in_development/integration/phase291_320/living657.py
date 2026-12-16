"""CPU-only incremental mapping of the exact private 286-image living room set.

Run with the historical P475 wheel and this integration directory on PYTHONPATH.
Each stage requires a new output directory. Only the prepare stage opens originals.
"""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import resource
import shutil
import signal
import sqlite3
from time import monotonic
import run_phase326_room_train_map as base
from run_phase326_room_train_map import require,digest,write_stage

LEGACY="c7c0c65a487db4ee629c3b55ba15b05ad0c4c2e65187dd10b6ffeab559c81338"
SET="fa609bbdf70d631584b6bc84aa31e437f82f206f3cc87ad31216527813aaa897"
NAMES=[f"LivingRoom_{i:04}.jpg" for i in range(1,287)]
SIZE=(3840,2160)
THREADS=3
SEED=17


def limits(out):
    require(shutil.disk_usage(out).free>=10<<30,"Disk reserve")
    require(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss<=13<<30,"RSS")


def check_set(images):
    require(images.is_dir() and not images.is_symlink(),"Image directory")
    files=[images/name for name in NAMES]
    require(all(not f.is_symlink() and f.is_file() for f in files),"Missing original")
    manifest="".join(f"{f.name} {digest(f)}\n" for f in files).encode()
    require(sha256(manifest).hexdigest()==SET,"Input set drift")


def prepare(images,out):
    from PIL import Image
    check_set(images)
    for name in NAMES:
        with Image.open(images/name) as im:
            require(im.format=="JPEG" and im.mode=="RGB" and im.size==SIZE and
                    im.getexif().get(274,1)==1,"Unexpected orientation, size or encoding")
            im.verify()
    staged=out/"images"
    records=base.stage_images(images,staged,NAMES)
    check_set(staged)
    write_stage(out/"staged.json",training_views=records,size=SIZE)
    return dict(staged=digest(out/"staged.json"),source_reads=len(NAMES))


def authenticated(folder,expected,stage):
    report=folder/"report.json"
    require(digest(report)==expected,"Stage pin")
    r=json.loads(report.read_bytes())
    require(r["status"]=="PASS" and r["stage"]==stage and r["input"]==SET and
            r["script"]==digest(Path(__file__)),"Stage identity")
    return r


def graph(file):
    result=base.database_inventory(file,NAMES)
    with sqlite3.connect(file.resolve().as_uri()+"?mode=ro&immutable=1",uri=True) as db:
        require(db.execute("PRAGMA integrity_check").fetchone()==("ok",),"SQLite")
        names=dict(db.execute("SELECT image_id,name FROM images"))
        edges={name:set() for name in NAMES}
        total=0
        for pair,n in db.execute("SELECT pair_id,rows FROM two_view_geometries WHERE rows>=30"):
            i,j=divmod(pair,base.PAIR_FACTOR)
            edges[names[i]].add(names[j])
            edges[names[j]].add(names[i])
            total+=n
    seen=set()
    sizes=[]
    for name in NAMES:
        if name in seen:
            continue
        todo=[name]
        length=0
        while todo:
            key=todo.pop()
            if key in seen:
                continue
            seen.add(key)
            length+=1
            todo.extend(edges[key]-seen)
        sizes.append(length)
    result.update(strong_components=sorted(sizes,reverse=True),strong_inliers=total,
                  weak=[name for name in NAMES if len(edges[name])<2])
    return result


def match(pc,images,out):
    file=out/"training.db"
    extract=pc.FeatureExtractionOptions(max_image_size=1600,num_threads=THREADS,use_gpu=False)
    extract.sift.max_num_features=4096
    pc.extract_features(str(file),str(images),image_names=NAMES,camera_mode=pc.CameraMode.SINGLE,
                        camera_model="PINHOLE",extraction_options=extract,device=pc.Device.cpu)
    write_stage(out/"features.json",sha256=digest(file),max_image_size=1600,max_features=4096)
    print("features closed",flush=True)
    limits(out)
    settings=pc.FeatureMatchingOptions(num_threads=THREADS,use_gpu=False)
    pairing=pc.SequentialPairingOptions(overlap=12,quadratic_overlap=True,loop_detection=False,
                                        num_threads=THREADS)
    pc.match_sequential(str(file),matching_options=settings,pairing_options=pairing,device=pc.Device.cpu)
    return dict(database=digest(file),graph=graph(file),features=digest(out/"features.json"),
                overlap=12,quadratic=True,model="PINHOLE",source_reads=0)


def inspect(pc,np,path):
    recon=pc.Reconstruction(str(path))
    summary=base.model_inventory(np,recon,NAMES)
    require(summary["camera"]["size"]==list(SIZE),"Map size")
    registered=sorted(recon.reg_image_ids(),key=lambda i:recon.image(i).name)
    counts=[int(recon.image(i).num_points3D()) for i in registered]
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


def mapping(pc,np,images,file,pin,out):
    require(digest(file)==pin,"DB changed")
    private=out/"mapping.db"
    shutil.copyfile(file,private)
    require(digest(private)==pin,"Mapping copy")
    dest=out/"models"
    dest.mkdir()
    settings=pc.IncrementalPipelineOptions(num_threads=THREADS,random_seed=SEED,ba_use_gpu=False,
             multiple_models=True,ba_global_max_num_iterations=35,max_runtime_seconds=1500)
    maps=pc.incremental_mapping(str(private),str(images),str(dest),options=settings)
    require(len(maps)>0,"No sparse model")
    models={int(k):dict(images=v.num_reg_images(),points=v.num_points3D()) for k,v in maps.items()}
    key=min(models,key=lambda k:(-models[k]["images"],-models[k]["points"],k))
    model=dest/str(key)
    summary=inspect(pc,np,model)
    require((summary["total"],summary["points"])==(models[key]["images"],models[key]["points"]),"Map readback")
    require(digest(file)==pin,"Original DB changed")
    write_stage(out/"poses.json",**summary)
    files={p.name:digest(p) for p in model.iterdir() if p.is_file()}
    require({"images.bin","cameras.bin","points3D.bin"}<=files.keys(),"Model files")
    return dict(models=models,chosen=key,files=files,poses=digest(out/"poses.json"),
                mapped=summary["total"],points=summary["points"],source_reads=0,database=pin,
                mapping_db=digest(private),disposition="REVIEW")


def main(a):
    os.umask(0o077)
    start=monotonic()
    signal.alarm(1790)
    out=a.out.resolve()
    out.mkdir(mode=0o700)
    limits(out)
    require(digest(Path(base.__file__))==LEGACY,"P326 helper drift")
    require(os.environ.get("OMP_NUM_THREADS")=="3" and all(os.environ.get(k)=="1"
            for k in ("OPENBLAS_NUM_THREADS","VECLIB_MAXIMUM_THREADS","MKL_NUM_THREADS")),"Threads")
    base.authenticate_pycolmap(a.wheel)
    import pycolmap as pc
    import numpy as np
    require(pc.__version__==base.PYCOLMAP_VERSION,"Wheel")
    pc.set_random_seed(SEED)
    if a.stage=="prepare":
        result=prepare(Path("../../../My Living Room/Extracted Photos"),out)
    else:
        staged=a.prepared.resolve(strict=True)
        prep=authenticated(staged,a.prepared_sha,"prepare")
        require(digest(staged/"staged.json")==prep["staged"],"Stage manifest")
        images=staged/"images"
        check_set(images)
        require(sorted(x.name for x in images.iterdir())==NAMES,"Unexpected staging member")
        if a.stage=="match":
            result=match(pc,images,out)
        else:
            r=authenticated(a.match,a.match_sha,"match")
            require(r["prepared"]==a.prepared_sha,"Different preparation")
            result=mapping(pc,np,images,a.match/"training.db",r["database"],out)
            result["match"]=a.match_sha
        result["prepared"]=a.prepared_sha
        check_set(images)
    limits(out)
    write_stage(out/"report.json",status="PASS",stage=a.stage,script=digest(Path(__file__)),helper=LEGACY,
                wheel=base.WHEEL_SHA256,pc=pc.__version__,numpy=np.__version__,threads=THREADS,
                seed=SEED,gpu=False,input=SET,frames=len(NAMES),test_reads=0,elapsed=monotonic()-start,
                rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,**result)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=["prepare","match","map"])
    parser.add_argument("--wheel",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--prepared",type=Path)
    parser.add_argument("--prepared-sha")
    parser.add_argument("--match",type=Path)
    parser.add_argument("--match-sha")
    main(parser.parse_args())

