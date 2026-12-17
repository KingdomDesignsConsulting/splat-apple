"""Independent direct anchors at frozen offsets for one short temporal hop."""
import argparse
from contextlib import closing
import json
import os
from pathlib import Path
import signal
import subprocess

import living670 as shared
from living670 import digest, receipt, require, write_stage

SHARED = "63021bc88046a8e849e17d1051c41b5678d2b4e0df18e9390e6fedd7779ba2dd"
OFFSETS = (5, 10)
REQUIRED = 4


def train_paths(a, photos, targets, short):
    require(digest(a.inventory) == a.inventory_sha, "Encoded training inventory")
    inv = json.loads(a.inventory.read_bytes())
    require(inv["manifest"] == short.TRAIN_MANIFEST and inv["native_receipt"] == shared.NATIVE_CONTROL,
            "Frozen training ancestry")
    native = receipt(a.decoded, shared.NATIVE_CONTROL)
    require(native["stage"] == "validate" and native["evaluation"] is None and not native["gpu"] and
            native["map"] == a.map_sha and native["transport"] == "consecutive-native-frames", "Train lineage")
    paths = {}
    for name in targets:
        end = photos[name]["source_frame"]
        for index in range(end-max(OFFSETS),end+1):
            row = inv["frames"][str(index)]
            path = a.decoded / "train-tracking-only" / row["name"]
            require(path.name == row["name"] and path.name.startswith("Train_") and
                    not path.is_symlink() and digest(path) == row["sha256"], "Pinned train frame")
            paths[index] = path
        require(digest(paths[end]) == photos[name]["sha256"], "Pinned train target")
    return paths


def main(a):
    os.umask(0o077)
    signal.alarm(480)
    short = shared.short
    prior = short.previous
    require(all(os.environ.get(k) == "1" for k in prior.THREADS), "CPU thread bounds")
    require(digest(Path(shared.__file__)) == SHARED and digest(Path(short.__file__)) == shared.SHORT and
            digest(Path(prior.__file__)) == short.SOURCE and digest(Path(prior.base.__file__)) == prior.BASE, "Frozen sources")
    prior.base.authenticate_pycolmap(a.wheel)
    import cv2 as cv
    import numpy as np
    import pycolmap as pc
    from PIL import Image
    import localize_phase326_room_dev as api
    for k in prior.THREADS:
        os.environ[k] = "1"
    cv.setNumThreads(0)
    cv.ocl.setUseOpenCL(False)
    require(digest(Path(api.__file__)) == prior.LOCAL and cv.getNumThreads() == 1 and not cv.ocl.useOpenCL() and
            cv.__version__ == "5.0.0" and pc.__version__ == "3.13.0" and not pc.has_cuda, "Frozen CPU runtime")
    pc.set_random_seed(326)
    qualified = receipt(a.short_controls, shared.SHORT_CONTROL)
    require(qualified["approved"] and qualified["script"] == shared.SHORT and qualified["map"] == a.map_sha and
            qualified["accepted"] == 4 and qualified["evaluation"] is None, "Prior short gate")
    map_args = argparse.Namespace(**vars(a))
    map_args.stage = "validate"
    map_args.validation = map_args.evaluation = None
    model, db, _, _, _ = prior.freeze(map_args)
    original = receipt(a.controls, short.CONTROLS)
    k = original["intrinsics"]
    train = pc.Reconstruction(str(model))
    require(train.num_reg_images() == 250 and train.cameras[1].params.tolist() == k, "Exact map and calibration")
    camera = pc.Camera(model="PINHOLE",width=3840,height=2160,params=k)
    views = {r.name:r for r in train.images.values()}
    prior.limit(a.out.parent)
    a.out.mkdir(mode=0o700)
    training = a.stage == "validate"
    if training:
        require(a.evaluation is None and a.video is None and a.prior is None and a.validation is None, "Train-only gate")
        require(digest(a.train_manifest) == short.TRAIN_MANIFEST, "Pinned training index")
        photos = json.loads(a.train_manifest.read_bytes())["photos"]
        selected = {f"LivingRoom_{i:04d}.jpg":photos[f"LivingRoom_{i:04d}.jpg"] for i in short.CONTROL_IDS}
        source_to_name = {r["source_frame"]: n for n,r in photos.items()}
        require(len(source_to_name) == len(photos), "Unique training indices")
        paths = train_paths(a,photos,selected,short)
        extent = float(np.linalg.norm(np.ptp([v.projection_center() for v in views.values()],axis=0)))
        require(extent > 0, "Training geometry")
    else:
        gate = receipt(a.validation,a.validation_sha)
        require(gate["approved"] and gate["script"] == digest(Path(__file__)) and gate["map"] == a.map_sha and
                gate["stage"] == "validate" and gate["short_controls"] == shared.SHORT_CONTROL and
                gate["accepted"] >= REQUIRED and gate["evaluation"] is None, "Need qualified independent-anchor controls")
        old = receipt(a.prior,shared.PRIOR)
        ev = receipt(a.evaluation,prior.EVAL)
        require(old["map"] == a.map_sha and old["script"] == shared.SHORT and old["validation"] == shared.SHORT_CONTROL and
                old["evaluation"] == prior.EVAL and len(old["accepted"]) == 2 and len(old["rejected"]) == 22 and
                ev["eval_only"] and not ev["training_use"] and ev["size"] == prior.SIZE, "Sealed evaluation lineage")
        selected = {row["name"]:row for row in old["rejected"]}
        require(len(selected)==22, "Unique rejected query identities")
        targets = sorted({row["source_frame"] for row in selected.values()})
        require(len(targets)==22 and min(targets)>=max(OFFSETS) and
                digest(a.video)==ev["video_sha256"] and digest(a.ffmpeg)==ev["ffmpeg"], "Exact sealed decoder inputs")
        windows = [(end-max(OFFSETS),end) for end in targets]
        indices = sorted({n for lo,hi in windows for n in range(lo,hi+1)})
        require(len(indices)<=242, "Bounded evaluation decode")
        folder = a.out / "tracking-only"
        folder.mkdir(mode=0o700)
        joins = "+".join(f"between(n\\,{lo}\\,{hi})" for lo,hi in windows)
        vf = "select="+joins+",scale="+ev["transform"].split(",scale=",1)[1]
        cmd = [str(a.ffmpeg),"-nostdin","-hide_banner","-loglevel","error","-threads","1","-i",str(a.video),
               "-map","0:v:0","-an","-sn","-dn","-filter_threads","1","-vf",vf,"-fps_mode","passthrough","-c:v",
               "mjpeg","-threads","1","-q:v","2","-map_metadata","-1","-n",str(folder/"Track_%04d.jpg")]
        subprocess.run(cmd,check=True,timeout=240)
        paths = dict(zip(indices,sorted(folder.glob("Track_*.jpg")),strict=True))
        for name,row in selected.items():
            require(row["source_frame"]==ev["photos"][name]["source_frame"] and
                    digest(paths[row["source_frame"]])==row["sha256"]==ev["photos"][name]["sha256"],
                    "Exact sealed test target")
    anchor_indices = sorted({r["source_frame"]-off for r in selected.values() for off in OFFSETS})
    require(len(anchor_indices)<=44, "Bounded additional queries")
    anchor_names = sorted({paths[i].name for i in anchor_indices})
    require(len(anchor_names) == len(anchor_indices) and len({paths[i].parent for i in anchor_indices}) == 1, "Unique anchor frames")
    query_db = a.out / "anchors.db"
    prior.extract(pc,paths[anchor_indices[0]].parent,anchor_names,camera,query_db)

    def pixels(path):
        with Image.open(path) as im:
            require(im.size == (3840,2160), "Native frame")
            return np.asarray(im.convert("L").resize((1920,1080),Image.Resampling.LANCZOS))

    trials, recovered = [], []
    with closing(api.open_db(db)) as refs, closing(api.open_db(query_db)) as queries:
        identifiers = api.database_records(queries)
        require(set(identifiers) == set(anchor_names), "Exact anchor query identities")
        for name,entry in selected.items():
            prior.limit(a.out)
            end = entry["source_frame"]
            trial = dict(target=name,attempts=[],passed=False)
            trials.append(trial)
            for offset in OFFSETS:
                index = end-offset
                report = dict(offset=offset)
                trial["attempts"].append(report)
                excluded = {name,source_to_name.get(index)} if training else set()
                pool = [v for n,v in views.items() if n not in excluded]
                anchor = short.direct_anchor(np,pc,api,train,camera,refs,queries,identifiers[paths[index].name][0],pool)
                if anchor is None:
                    report["reason"] = "no_direct_anchor"
                    continue
                class Frames:
                    def __len__(self):
                        return offset+1
                    def __iter__(self):
                        return (pixels(paths[i]) for i in range(index,end+1))
                pose,quality,points = shared.transport(cv,np,pc,api,camera,Frames(),anchor,name)
                report.update(anchor=anchor[1],quality=quality,pose=pose is not None)
                if pose is not None:
                    if training:
                        report["sanity"] = shared.audit_truth(np,views[name],pose,*points[:2],k,extent)
                        trial["sanity"] = report["sanity"]
                        trial["passed"] = report["sanity"]["passed"]
                    else:
                        recovered.append(dict(name=name,**ev["photos"][name],quality=quality,
                                              w2c=pose.matrix().tolist(),method="independent-short-anchor"))
                    # Stop at first geometrically accepted attempt, before consulting truth for another.
                    break
    require(camera.params.tolist() == k, "Calibration held fixed")
    if training:
        count = sum(r["passed"] for r in trials)
        write_stage(a.out/"report.json",status="PASS",stage="validate",script=digest(Path(__file__)),map=a.map_sha,
                    short_controls=shared.SHORT_CONTROL,evaluation=None,total=12,required=REQUIRED,accepted=count,
                    approved=count>=REQUIRED and all(r.get("sanity",{"passed":True})["passed"] for r in trials),
                    offsets=OFFSETS,trials=trials,training_use=False,gpu=False)
    else:
        accepted = old["accepted"]+recovered
        names = {r["name"] for r in recovered}
        rejected = [r for r in old["rejected"] if r["name"] not in names]
        require(len(accepted)+len(rejected)==24 and digest(a.video)==ev["video_sha256"], "Fixed evaluation partition")
        write_stage(a.out/"report.json",status="PASS",stage="localize",script=digest(Path(__file__)),map=a.map_sha,
                    prior=shared.PRIOR,validation=a.validation_sha,evaluation=prior.EVAL,size=prior.SIZE,intrinsics=k,
                    total=24,accepted=accepted,rejected=rejected,trials=trials,decoded_frames=len(paths),
                    anchor_queries=len(anchor_indices),training_use=False,gpu=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("validate","localize"))
    required = ("controls","short-controls","mapping","match","wheel","out")
    for name in (*required,"train-manifest","decoded","inventory","validation","evaluation","prior","video","ffmpeg"):
        parser.add_argument("--"+name,type=Path,required=name in required)
    for name in ("map-sha","inventory-sha","validation-sha"):
        parser.add_argument("--"+name,required=name=="map-sha")
    main(parser.parse_args())
