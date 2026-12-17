"""Resume the sealed Phase 671 match pass with consistent empty-bank handling."""
import argparse
from contextlib import closing
import json
import os
from pathlib import Path
import signal
from time import monotonic

import living671anchor as original
from living671anchor import digest, require, receipt, write_stage

ORIGINAL = "0acbe28fe88b88d31a3c0e155c38140d88e131d212f6110a4c9708d400aaf908"
CONTROL = "df35e7a4036b9bba343a614c2d59214f9b04a62c8045bc1b2c96e11983240db2"
CHECKPOINT = "b3e8411b8cf7fb71b6a14ae79300dd53153d1c962bea821e697520bb32868e89"
TRAIN_DB = {
    "anchors.db":"534bafa01f209031eb5d524044a1373636a756b797adbeeb6d0f23f9d2cf342b",
    "contrast.db":"c2ce5e8df1160fb15e9198447c10ef56ed92cbc0258d1b120af57dcc5af7f7e2",
}


def count(db,qid):
    p = db.execute("SELECT rows,cols,data FROM keypoints WHERE image_id=?",(qid,)).fetchone()
    d = db.execute("SELECT rows,cols,data FROM descriptors WHERE image_id=?",(qid,)).fetchone()
    require(p is not None and d is not None and p[0]==d[0] and 0<=p[0]<=100000 and
            p[1] in {2,4,6} and d[1]==128,"Consistent anchor feature dimensions")
    if p[0]==0:
        require(p[2] in (None,b"") and d[2] in (None,b""),"Consistent empty anchor storage")
    else:
        require(p[2] is not None and d[2] is not None and len(p[2])==4*p[0]*p[1] and
                len(d[2])==d[0]*d[1],"Consistent nonempty anchor storage")
    return p[0]


def training(a,api,control):
    result = {}
    for name,pin in TRAIN_DB.items():
        path = a.training / name
        require(digest(path)==pin,"Exact qualified training features")
        with closing(api.open_db(path)) as db:
            ids = {qid for qid,_ in api.database_records(db).values()}
            keys = {r[0] for r in db.execute("SELECT image_id FROM keypoints")}
            descriptors = {r[0] for r in db.execute("SELECT image_id FROM descriptors")}
            require(len(ids)==48 and ids==keys==descriptors,"Every training image has keyed features")
            sizes = [count(db,qid) for qid in sorted(ids)]
            require(min(sizes)>0,"Empty-feature skip did not affect the training gate")
            result[name] = dict(sha256=pin,rows=len(sizes),minimum_features=min(sizes),maximum_features=max(sizes))
    return dict(trials=control["trials"],total=control["total"],accepted=control["accepted"],
                required=control["required"],complementary=control["complementary"],
                minimum_complementary=control["minimum_complementary"],anchor_controls=original.ANCHOR_CONTROL,
                approved=True,compatibility=dict(rule="consistent paired zero entries only",training_db=result))


def cached_inputs(a,ev):
    require(digest(a.checkpoint)==CHECKPOINT,"Frozen interrupted artifact inventory")
    info = json.loads(a.checkpoint.read_bytes())
    require(info["status"]=="INTERRUPTED_AFTER_FEATURE_EXTRACTION" and info["original_source"]==ORIGINAL and
            info["gate"]==CONTROL and info["map"]==a.map_sha and info["source_video"]==ev["video_sha256"] and
            info["decoder"]==ev["ffmpeg"],"Checkpoint lineage")
    files = [p for p in a.staged.rglob("*") if p.is_file()]
    require(len(files)==502 and len(list(a.staged.iterdir()))==4 and
            {str(p.relative_to(a.staged)):digest(p) for p in files if not p.is_symlink()}==info["files"] and
            digest(a.staged.with_suffix(".log"))==info["failed_log"],"Immutable artifact and failed-log hashes")


def main(a):
    os.umask(0o077)
    signal.alarm(900)
    start = monotonic()
    shared = original.shared
    short = shared.short
    prior = short.previous
    require(all(os.environ.get(k)=="1" for k in prior.THREADS),"CPU thread bounds")
    require(digest(Path(original.__file__))==ORIGINAL and digest(Path(shared.__file__))==original.SHARED and
            digest(Path(short.__file__))==shared.SHORT and digest(Path(prior.__file__))==short.SOURCE and
            digest(Path(prior.base.__file__))==prior.BASE,"Frozen helpers")
    prior.base.authenticate_pycolmap(a.wheel)
    import localize_phase326_room_dev as api
    require(digest(Path(api.__file__))==prior.LOCAL,"Frozen localization helper")
    for key in prior.THREADS:
        os.environ[key]="1"
    control = receipt(a.training,CONTROL)
    require(control["script"]==ORIGINAL and control["stage"]=="validate" and control["evaluation"] is None and
            control["map"]==a.map_sha and control["approved"] and control["accepted"]==6 and
            control["complementary"]==2,"Exact original numerical gate")
    prior.limit(a.out.parent)
    a.out.mkdir(mode=0o700)
    source = digest(Path(__file__))
    proof = training(a,api,control)
    if a.stage=="validate":
        require(all(getattr(a,k) is None for k in ("validation","checkpoint","evaluation","prior","video","ffmpeg","staged")),
                "Train-only compatibility")
        write_stage(a.out/"report.json",status="PASS",stage="validate",script=source,original=ORIGINAL,
                    original_training=CONTROL,map=a.map_sha,evaluation=None,training_use=False,gpu=False,**proof)
        return

    gate = receipt(a.validation,a.validation_sha)
    require(gate["stage"]=="validate" and gate["script"]==source and gate["evaluation"] is None and
            gate["map"]==a.map_sha and gate["original_training"]==CONTROL and
            all(gate[k]==v for k,v in proof.items()),"Exact repaired-source compatibility gate")
    old = receipt(a.prior,original.PHASE670)
    ev = receipt(a.evaluation,prior.EVAL)
    require(old["map"]==a.map_sha and old["script"]==original.ANCHOR_SOURCE and old["validation"]==original.ANCHOR_CONTROL and
            old["evaluation"]==prior.EVAL and len(old["accepted"])==4 and len(old["rejected"])==20 and
            ev["eval_only"] and not ev["training_use"] and ev["size"]==prior.SIZE and ev["ffmpeg"]==original.FFMPEG and
            digest(a.video)==ev["video_sha256"] and digest(a.ffmpeg)==ev["ffmpeg"],"Same sealed evaluation and decoder")
    cached_inputs(a,ev)
    selected = {row["name"]:row for row in old["rejected"]}
    targets = sorted({row["source_frame"] for row in selected.values()})
    indices = sorted({i for end in targets for i in range(max(0,end-10),min(508,end+10)+1)})
    require(len(selected)==len(targets)==20 and len(indices)==420,"Identical fixed evaluation windows")
    paths = dict(zip(indices,sorted((a.staged/"tracking-only").glob("Track_*.jpg")),strict=True))
    for name,row in selected.items():
        require(row["source_frame"]==ev["photos"][name]["source_frame"] and
                digest(paths[row["source_frame"]])==row["sha256"]==ev["photos"][name]["sha256"],"Exact sealed test target")
    anchor_indices = sorted({end+off for end in targets for off in original.OFFSETS if end+off in paths})
    names = {paths[i].name for i in anchor_indices}
    equalized = {paths[i].name:paths[i].stem+".png" for i in anchor_indices}
    require(len(anchor_indices)==80 and len(names)==80 and
            set(equalized.values())=={p.name for p in (a.staged/"contrast-only").glob("Track_*.png")},
            "Exact fixed anchor identities")
    map_args = argparse.Namespace(**vars(a))
    map_args.stage = "validate"
    map_args.validation = map_args.evaluation = None
    model,db,_,_,_ = prior.freeze(map_args)
    direct = receipt(a.controls,short.CONTROLS)
    k = direct["intrinsics"]
    import cv2 as cv
    import numpy as np
    import pycolmap as pc
    from PIL import Image
    cv.setNumThreads(0)
    cv.ocl.setUseOpenCL(False)
    require(cv.getNumThreads()==1 and not cv.ocl.useOpenCL() and cv.__version__=="5.0.0" and
            pc.__version__=="3.13.0" and not pc.has_cuda,"Same CPU runtimes")
    pc.set_random_seed(326)
    train = pc.Reconstruction(str(model))
    require(train.num_reg_images()==250 and train.cameras[1].params.tolist()==k,"Same frozen map and calibration")
    camera = pc.Camera(model="PINHOLE",width=3840,height=2160,params=k)
    pool = list({r.name:r for r in train.images.values()}.values())

    def pixels(path):
        with Image.open(path) as im:
            require(im.size==(3840,2160),"Exact native dimensions")
            return np.asarray(im.convert("L").resize((1920,1080),Image.Resampling.LANCZOS))

    trials,recovered = [],[]
    with closing(api.open_db(db)) as refs, closing(api.open_db(a.staged/"anchors.db")) as queries, \
            closing(api.open_db(a.staged/"contrast.db")) as improved:
        identifiers = api.database_records(queries)
        alternate_ids = api.database_records(improved)
        require(set(identifiers)==names and set(alternate_ids)==set(equalized.values()),"Same anchor query identities")
        for name,entry in selected.items():
            prior.limit(a.out)
            end = entry["source_frame"]
            trial = dict(target=name,attempts=[],passed=False)
            trials.append(trial)
            for offset in original.OFFSETS:
                index = end+offset
                report = dict(offset=offset)
                trial["attempts"].append(report)
                if index not in paths:
                    report["reason"] = "outside_native_bounds"
                    continue
                native_name = paths[index].name
                variants = (("native",queries,identifiers[native_name][0]),
                            ("clahe",improved,alternate_ids[equalized[native_name]][0]))
                report["variants"] = []
                pose = None
                for method,database,qid in variants:
                    attempt = dict(method=method)
                    report["variants"].append(attempt)
                    if count(database,qid)==0:
                        attempt["reason"] = "no_direct_anchor_empty_features"
                        continue
                    anchor = short.direct_anchor(np,pc,api,train,camera,refs,database,qid,pool)
                    if anchor is None:
                        attempt["reason"] = "no_direct_anchor"
                        continue
                    direction = 1 if end>index else -1

                    class Frames:
                        def __len__(self):
                            return abs(offset)+1
                        def __iter__(self):
                            return (pixels(paths[i]) for i in range(index,end+direction,direction))

                    pose,quality,points = shared.transport(cv,np,pc,api,camera,Frames(),anchor,name)
                    attempt.update(anchor=anchor[1],quality=quality,pose=pose is not None)
                    if pose is not None:
                        trial.update(offset=offset,anchor_variant=method)
                        recovered.append(dict(name=name,**ev["photos"][name],quality=quality,w2c=pose.matrix().tolist(),
                                              method="bidirectional-independent-anchor",anchor_offset=offset,anchor_variant=method))
                        break
                if pose is not None:
                    break
            print(name,bool(trial.get("anchor_variant")),flush=True)
    accepted = old["accepted"]+recovered
    recovered_names = {r["name"] for r in recovered}
    rejected = [r for r in old["rejected"] if r["name"] not in recovered_names]
    require(len(accepted)+len(rejected)==24 and camera.params.tolist()==k and digest(a.video)==ev["video_sha256"],
            "Exact frozen outcome partition and calibration")
    cached_inputs(a,ev)
    write_stage(a.out/"report.json",status="PASS",stage="localize",script=source,map=a.map_sha,
                prior=original.PHASE670,validation=a.validation_sha,evaluation=prior.EVAL,size=prior.SIZE,intrinsics=k,
                total=24,accepted=accepted,rejected=rejected,trials=trials,decoded_frames=len(paths),
                anchor_queries=len(anchor_indices),training_use=False,gpu=False,source_video=ev["video_sha256"],
                ffmpeg=original.FFMPEG,checkpoint=CHECKPOINT,original_source=ORIGINAL,elapsed=monotonic()-start)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("validate","localize"))
    required = ("training","wheel","out")
    for name in (*required,"controls","mapping","match","validation","prior","evaluation","checkpoint","staged","video","ffmpeg"):
        p.add_argument("--"+name,type=Path,required=name in required)
    p.add_argument("--map-sha",required=True)
    p.add_argument("--validation-sha")
    main(p.parse_args())
