"""Bidirectional independent short anchors with a query-only contrast arm."""
import argparse
from contextlib import closing
import json
import os
from pathlib import Path
import signal
import subprocess
from time import monotonic

import living670 as shared
from living670 import digest, receipt, require, write_stage

SHARED = "63021bc88046a8e849e17d1051c41b5678d2b4e0df18e9390e6fedd7779ba2dd"
PHASE670 = "3c84bc0c171459465507bfe36593a305adbdf6c8c6dcda507d795d6f23a5d5d0"
ANCHOR_SOURCE = "5aa46a552007ea6d31e6332beddfb9479404f8e544aa6be478610a822e2c473c"
ANCHOR_CONTROL = "f1823184023ea22e4b7e4621815ba3692c0477c2a5c2159f57eb295a6bcb8805"
FFMPEG = "653dc524ca0e09194ccd449ad47bdb4a298b717af9b8463308ad76c71340eebc"
OFFSETS = (-5, 5, -10, 10)
REQUIRED = 4
MIN_NEW_ROUTE = 1
CLAHE_CLIP = 2.
CLAHE_GRID = (8, 8)


def decode(a, video, targets, source_count, thread_count, prefix, tone):
    radius = max(abs(off) for off in OFFSETS)
    windows = [(max(0,end-radius),min(source_count-1,end+radius)) for end in targets]
    indices = sorted({n for lo,hi in windows for n in range(lo,hi+1)})
    require(len(indices) <= (2*radius+1)*len(targets), "Bounded frame decode")
    folder = a.out / "tracking-only"
    folder.mkdir(mode=0o700)
    joins = "+".join(f"between(n\\,{lo}\\,{hi})" for lo,hi in windows)
    threads = str(thread_count)
    cmd = [str(a.ffmpeg),"-nostdin","-hide_banner","-loglevel","error","-threads",threads,"-i",str(video),
           "-map","0:v:0","-an","-sn","-dn","-filter_threads",threads,"-vf","select="+joins+","+tone,
           "-fps_mode","passthrough","-c:v","mjpeg","-threads",threads,"-q:v","2","-map_metadata","-1",
           "-frames:v",str(len(indices)),"-n",str(folder/(prefix+"_%04d.jpg"))]
    subprocess.run(cmd,check=True,timeout=500)
    return dict(zip(indices,sorted(folder.glob(prefix+"_*.jpg")),strict=True))


def main(a):
    os.umask(0o077)
    signal.alarm(1200)
    start = monotonic()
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
    qualified = receipt(a.anchor_controls, ANCHOR_CONTROL)
    require(qualified["approved"] and qualified["script"] == ANCHOR_SOURCE and qualified["map"] == a.map_sha and
            qualified["accepted"] == 4 and qualified["evaluation"] is None, "Prior independent-anchor gate")
    require(digest(a.ffmpeg) == FFMPEG, "Exact CPU decoder")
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
        manifest = json.loads(a.train_manifest.read_bytes())
        require(digest(a.train_video) == manifest["video_sha256"], "Exact train video")
        photos = manifest["photos"]
        selected = {f"LivingRoom_{i:04d}.jpg":photos[f"LivingRoom_{i:04d}.jpg"] for i in short.CONTROL_IDS}
        source_to_name = {r["source_frame"]: n for n,r in photos.items()}
        require(len(source_to_name) == len(photos), "Unique training indices")
        paths = decode(a,a.train_video,sorted(r["source_frame"] for r in selected.values()),5712,2,"Train",short.TONEMAP)
        for name,row in selected.items():
            require(digest(paths[row["source_frame"]]) == row["sha256"], "Exact sealed train target")
        extent = float(np.linalg.norm(np.ptp([v.projection_center() for v in views.values()],axis=0)))
        require(extent > 0, "Training geometry")
    else:
        control = receipt(a.validation,a.validation_sha)
        require(control["approved"] and control["script"] == digest(Path(__file__)) and control["map"] == a.map_sha and
                control["stage"] == "validate" and control["anchor_controls"] == ANCHOR_CONTROL and
                control["accepted"] >= REQUIRED and control["complementary"] >= MIN_NEW_ROUTE and
                control["evaluation"] is None,"Need qualified complementary controls")
        old = receipt(a.prior,PHASE670)
        ev = receipt(a.evaluation,prior.EVAL)
        require(old["map"] == a.map_sha and old["script"] == ANCHOR_SOURCE and old["validation"] == ANCHOR_CONTROL and
                old["evaluation"] == prior.EVAL and len(old["accepted"]) == 4 and len(old["rejected"]) == 20 and
                ev["eval_only"] and not ev["training_use"] and ev["size"] == prior.SIZE and ev["ffmpeg"] == FFMPEG and
                a.train_video is None and a.train_manifest is None, "Sealed evaluation lineage")
        selected = {row["name"]:row for row in old["rejected"]}
        targets = sorted({row["source_frame"] for row in selected.values()})
        require(len(selected)==len(targets)==20 and digest(a.video)==ev["video_sha256"], "Exact sealed decoder input")
        paths = decode(a,a.video,targets,509,1,"Track","scale="+ev["transform"].split(",scale=",1)[1])
        for name,row in selected.items():
            require(row["source_frame"]==ev["photos"][name]["source_frame"] and
                    digest(paths[row["source_frame"]])==row["sha256"]==ev["photos"][name]["sha256"],
                    "Exact sealed test target")
    anchor_indices = sorted({r["source_frame"]+off for r in selected.values() for off in OFFSETS
                             if r["source_frame"]+off in paths})
    require(len(anchor_indices)<=4*len(selected), "Bounded additional queries")
    anchor_names = sorted({paths[i].name for i in anchor_indices})
    require(len(anchor_names) == len(anchor_indices) and len({paths[i].parent for i in anchor_indices}) == 1, "Unique anchor frames")
    query_db = a.out / "anchors.db"
    prior.extract(pc,paths[anchor_indices[0]].parent,anchor_names,camera,query_db)
    contrast = a.out / "contrast-only"
    contrast.mkdir(mode=0o700)
    clahe = cv.createCLAHE(clipLimit=CLAHE_CLIP,tileGridSize=CLAHE_GRID)
    equalized = {}
    for i in anchor_indices:
        path = paths[i]
        with Image.open(path) as im:
            require(im.size == (3840,2160), "Native image")
            gray = np.asarray(im.convert("L"))
        name = path.stem + ".png"
        Image.fromarray(clahe.apply(gray)).save(contrast/name)
        equalized[path.name] = name
    contrast_db = a.out / "contrast.db"
    prior.extract(pc,contrast,sorted(equalized.values()),camera,contrast_db)

    def pixels(path):
        with Image.open(path) as im:
            require(im.size == (3840,2160), "Native frame")
            return np.asarray(im.convert("L").resize((1920,1080),Image.Resampling.LANCZOS))

    trials, recovered = [], []
    with closing(api.open_db(db)) as refs, closing(api.open_db(query_db)) as queries, \
            closing(api.open_db(contrast_db)) as improved:
        identifiers = api.database_records(queries)
        alternate_ids = api.database_records(improved)
        require(set(identifiers) == set(anchor_names) and set(alternate_ids) == set(equalized.values()),
                "Exact anchor query identities")
        for name,entry in selected.items():
            prior.limit(a.out)
            end = entry["source_frame"]
            trial = dict(target=name,attempts=[],passed=False)
            trials.append(trial)
            for offset in OFFSETS:
                index = end+offset
                report = dict(offset=offset)
                trial["attempts"].append(report)
                if index not in paths:
                    report["reason"] = "outside_native_bounds"
                    continue
                excluded = {name,source_to_name.get(index)} if training else set()
                pool = [v for n,v in views.items() if n not in excluded]
                native_name = paths[index].name
                variants = (("native",queries,identifiers[native_name][0]),
                            ("clahe",improved,alternate_ids[equalized[native_name]][0]))
                report["variants"] = []
                pose = None
                for method, database, qid in variants:
                    attempt = dict(method=method)
                    report["variants"].append(attempt)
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
                        if training:
                            attempt["sanity"] = shared.audit_truth(np,views[name],pose,*points[:2],k,extent)
                            trial["sanity"] = attempt["sanity"]
                            trial["passed"] = attempt["sanity"]["passed"]
                        else:
                            recovered.append(dict(name=name,**ev["photos"][name],quality=quality,
                                                  w2c=pose.matrix().tolist(),method="bidirectional-independent-anchor",
                                                  anchor_offset=offset,anchor_variant=method))
                        break
                # Stop at first geometrically accepted attempt, before consulting truth for another.
                if pose is not None:
                    break
    require(camera.params.tolist() == k, "Calibration held fixed")
    if training:
        count = sum(r["passed"] for r in trials)
        novel = sum(r["passed"] and (r["offset"]>0 or r["anchor_variant"]=="clahe") for r in trials)
        require(digest(a.train_video)==manifest["video_sha256"], "Training source integrity")
        write_stage(a.out/"report.json",status="PASS",stage="validate",script=digest(Path(__file__)),map=a.map_sha,
                    anchor_controls=ANCHOR_CONTROL,evaluation=None,total=12,required=REQUIRED,accepted=count,
                    complementary=novel,minimum_complementary=MIN_NEW_ROUTE,
                    approved=count>=REQUIRED and novel>=MIN_NEW_ROUTE and all(r.get("sanity",{"passed":True})["passed"] for r in trials),
                    offsets=OFFSETS,trials=trials,training_use=False,gpu=False,decoded_frames=len(paths),
                    anchor_queries=len(anchor_indices),source_video=manifest["video_sha256"],ffmpeg=FFMPEG,
                    elapsed=monotonic()-start)
    else:
        accepted = old["accepted"]+recovered
        names = {r["name"] for r in recovered}
        rejected = [r for r in old["rejected"] if r["name"] not in names]
        require(len(accepted)+len(rejected)==24 and digest(a.video)==ev["video_sha256"], "Fixed evaluation partition")
        write_stage(a.out/"report.json",status="PASS",stage="localize",script=digest(Path(__file__)),map=a.map_sha,
                    prior=PHASE670,validation=a.validation_sha,evaluation=prior.EVAL,size=prior.SIZE,intrinsics=k,
                    total=24,accepted=accepted,rejected=rejected,trials=trials,decoded_frames=len(paths),
                    anchor_queries=len(anchor_indices),training_use=False,gpu=False,source_video=ev["video_sha256"],
                    ffmpeg=FFMPEG,elapsed=monotonic()-start)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("validate","localize"))
    required = ("controls","anchor-controls","mapping","match","wheel","out","ffmpeg")
    for name in (*required,"train-manifest","train-video","validation","evaluation","prior","video"):
        parser.add_argument("--"+name,type=Path,required=name in required)
    for name in ("map-sha","validation-sha"):
        parser.add_argument("--"+name,required=name=="map-sha")
    main(parser.parse_args())
