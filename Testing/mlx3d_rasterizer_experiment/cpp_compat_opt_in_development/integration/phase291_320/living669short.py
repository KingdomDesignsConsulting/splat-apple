"""Isolated CPU temporal recovery from independently localized map-point tracks."""
import argparse
from contextlib import closing
import math
import json
import os
from pathlib import Path
import signal
import subprocess

import living668 as previous
from living668 import digest, receipt, require, write_stage

SOURCE = "46381f169280712e6b43e54c24e457cf26cc9dbe828290638206a5f667282311"
DIRECT = "633b3e378ff72f3c1ed8975e4a00a4de35b1f1e84765fecb5f86a89e591dbdb2"
CONTROLS = "45a245761a7343c42f76ab199313d6c8411fc7390d63aa70d4a81acf0b88b8df"
TRAIN_MANIFEST = "dcaa16afbeea4939c51eb1a09712593fcf4e8ce617833a69ab7a1174934fe85f"
FFMPEG = "653dc524ca0e09194ccd449ad47bdb4a298b717af9b8463308ad76c71340eebc"
TONEMAP = ("scale=out_primaries=bt709:out_transfer=linear,format=gbrpf32le,"
           "tonemap=hable:desat=2,scale=out_primaries=bt709:out_transfer=srgb:"
           "out_color_matrix=bt601:out_range=full,format=yuvj420p")
WINDOW = 35
CONTROL_IDS = (11, 32, 53, 73, 94, 115, 137, 158, 185, 205, 226, 256)
MIN_TEMPORAL_CONTROLS = 4


def inliers(np, pc, api, camera, pose, quality, uv, xyz):
    opts = pc.AbsolutePoseEstimationOptions()
    opts.ransac.max_error = api.MAX_ERROR
    opts.ransac.random_seed = api.SEED
    fit = pc.estimate_and_refine_absolute_pose(uv, xyz, camera, opts, pc.AbsolutePoseRefinementOptions())
    require(fit is not None and np.allclose(fit["cam_from_world"].matrix(), pose.matrix(), atol=1e-9, rtol=0),
            "Independent pose repeat")
    mask = np.asarray(fit["inlier_mask"], dtype=bool)
    require(mask.sum() == quality["inliers"], "Independent inlier count")
    return mask


def direct_anchor(np, pc, api, train, camera, db, query, qid, pool):
    xy = api.table_array(query, "keypoints", qid, np.float32, {2,4,6})[:,:2]
    descriptors = api.table_array(query, "descriptors", qid, np.uint8, {128})
    hypotheses, _ = previous.correspondences(api, db, descriptors, pool)
    pose, quality, pairs, uv, xyz, proof = previous.choose_pose(np, api, train, camera, xy, hypotheses)
    if pose is None:
        return None
    mask = inliers(np, pc, api, camera, pose, quality, uv, xyz)
    ids = np.asarray([p for _,p in pairs], dtype=np.uint64)[mask]
    require(len(np.unique(ids)) == len(ids), "Independent map point ids")
    return pose, quality, uv[mask], xyz[mask], ids, proof


def propagate(cv, np, camera, api, images, anchor, pose_for):
    # Convert native COLMAP corner-based points to OpenCV image sample centers.
    pose, _, uv, xyz, ids, _ = anchor
    co = np.asarray(uv*.5-.5, dtype=np.float32)
    im = next(images)[1]
    remaining = []
    for key, target in images:
        if len(co) < api.MIN_INLIERS:
            if key is not None:
                remaining.append((key, None, dict(reason="too_few_surviving_tracks", matches=len(co)), None))
            continue
        require(im.shape == target.shape == (1080,1920), "Flow image dimensions")
        options = dict(winSize=(41,41), maxLevel=3, criteria=(3,30,.01))
        forward, st, _ = cv.calcOpticalFlowPyrLK(im, target, co.reshape(-1,1,2), None, **options)
        require(forward is not None and st is not None, "Forward track")
        loc = forward[:,0,:]
        inside = (st[:,0] != 0) & np.isfinite(loc).all(axis=1)
        inside &= (loc[:,0] >= 2) & (loc[:,0] < 1918) & (loc[:,1] >= 2) & (loc[:,1] < 1078)
        co, xyz, ids, loc = co[inside], xyz[inside], ids[inside], loc[inside]
        if len(loc):
            back, st, _ = cv.calcOpticalFlowPyrLK(target, im, loc.reshape(-1,1,2), None, **options)
            require(back is not None and st is not None, "Backward track")
            discrepancy = np.linalg.norm(back[:,0,:]-co, axis=1)
            ok = (st[:,0] != 0) & np.isfinite(discrepancy) & (discrepancy <= .75)
            loc, xyz, ids = loc[ok], xyz[ok], ids[ok]
        # Remove image-sample collisions without reference to any estimated pose.
        sample = np.rint(loc).astype(int)
        _, index = np.unique(sample,axis=0,return_index=True)
        index.sort()
        co, xyz, ids, im = loc[index], xyz[index], ids[index], target
        if key is not None:
            native = (co.astype(float)+.5)*2
            found, quality = api.localize(camera,native,xyz)
            audit = pose_for(key,found,quality,native,xyz,ids)
            remaining.append((key,found,quality,audit))
    return remaining



def decode_training(args, pairs, manifest):
    require(digest(args.decoded_manifest)==args.decoded_sha,"Decoded training inventory")
    inventory = json.loads(args.decoded_manifest.read_bytes())
    require(inventory["manifest"]==TRAIN_MANIFEST and inventory["source"]==manifest["video_sha256"] and
            inventory["candidate"]=="e762797d55b312ac04f06399185a2cc2726f3adec8eb9db995ce0d01c510c624",
            "Exact immutable transport")
    original = receipt(args.decoded,inventory["receipt"])
    require(original["stage"]=="validate" and original["transport"]=="consecutive-native-frames" and
            original["script"]==inventory["candidate"] and original["map"]==args.map_sha and
            original["evaluation"] is None and not original["gpu"],"Prior train-only transport")
    photos = manifest["photos"]
    bounds = [(photos[a]["source_frame"],photos[b]["source_frame"]) for a,b in pairs]
    require(all(0 <= first < last <= 5711 and last-first<=WINDOW for first,last in bounds),
            "Bounded training intervals")
    frames = sorted({i for first,last in bounds for i in range(first,last+1)})
    require(len(frames)<=432,"Bounded decoded frames")
    decoded = {}
    for index in frames:
        entry = inventory["frames"][str(index)]
        name = entry["name"]
        require(name.startswith("Train_") and Path(name).name==name,"Immutable filename")
        p = args.decoded/"train-tracking-only"/name
        require(not p.is_symlink() and digest(p)==entry["sha256"],"Immutable decoded frame")
        decoded[index]=p
    for name in {name for pair in pairs for name in pair}:
        entry = photos[name]
        require(digest(decoded[entry["source_frame"]])==entry["sha256"],"Exact decoded training endpoint")
    return decoded


def main(args):
    os.umask(0o077)
    signal.alarm(600)
    require(all(os.environ.get(k)=="1" for k in previous.THREADS), "Thread limits")
    require(digest(Path(previous.__file__))==SOURCE, "Previous matcher")
    integration = Path(__file__).parent
    require(digest(Path(previous.base.__file__))==previous.BASE and
            digest(integration/"localize_phase326_room_dev.py")==previous.LOCAL, "Previous helpers")
    previous.base.authenticate_pycolmap(args.wheel)
    import cv2 as cv
    import numpy as np
    import pycolmap as pc
    from PIL import Image
    import localize_phase326_room_dev as api
    for k in previous.THREADS:
        os.environ[k] = "1"
    cv.setNumThreads(0)
    cv.ocl.setUseOpenCL(False)
    require(cv.getNumThreads()==1 and not cv.ocl.useOpenCL() and cv.__version__ == "5.0.0" and not pc.has_cuda and
            pc.__version__=="3.13.0", "CPU runtimes")
    pc.set_random_seed(326)
    baseline = receipt(args.controls, CONTROLS)
    require(baseline["approved"] and baseline["map"]==args.map_sha and baseline["script"]==SOURCE
            and len(baseline["accepted"])==9 and all(r["sanity"]["passed"] for r in baseline["accepted"]),
            "Exact independent controls")
    map_args = argparse.Namespace(**vars(args))
    map_args.stage = "validate"
    map_args.evaluation = map_args.validation = None
    model, db, frozen, _, _ = previous.freeze(map_args)
    previous.limit(args.out.parent)
    args.out.mkdir(mode=0o700)
    train = pc.Reconstruction(str(model))
    k = baseline["intrinsics"]
    require(train.num_reg_images()==250 and train.cameras[1].params.tolist()==k, "Map and lens")
    camera = pc.Camera(model="PINHOLE",width=3840,height=2160,params=k)
    views = {im.name:im for im in train.images.values()}

    def pixels(path):
        with Image.open(path) as frame:
            require(frame.size==(3840,2160), "Image dimensions")
            return np.asarray(frame.convert("L").resize((1920,1080),Image.Resampling.LANCZOS))

    if args.stage=="validate":
        require(args.evaluation is None and args.video is None and args.prior is None and
                args.validation is None, "Controls must remain train-only")
        prepared = receipt(args.prepared, previous.PREP)
        staged = args.prepared/"staged.json"
        require(digest(staged)==prepared["staged"] and not prepared["test_reads"], "Training pixels pin")
        hashes = {row["name"]:row["sha256"] for row in json.loads(staged.read_bytes())["training_views"]}
        require(digest(args.train_manifest)==TRAIN_MANIFEST,"Training extraction receipt")
        manifest = json.loads(args.train_manifest.read_bytes())
        require(manifest["status"]=="PASS" and manifest["size"]==previous.SIZE and
                {name:row["sha256"] for name,row in manifest["photos"].items()}==hashes,"Exact source timeline")
        all_pairs=[(f"LivingRoom_{i-1:04d}.jpg",f"LivingRoom_{i:04d}.jpg") for i in CONTROL_IDS]
        decoded=decode_training(args,all_pairs,manifest)
        diameter = float(np.linalg.norm(np.ptp([v.projection_center() for v in views.values()],axis=0)))
        reports = []
        with closing(api.open_db(db)) as connection:
            for index in CONTROL_IDS:
                names = [f"LivingRoom_{i:04d}.jpg" for i in (index-1,index)]
                first, target = views.get(names[0]), views[names[-1]]
                if first is None:
                    reports.append(dict(target=target.name,passed=False,reason="Unmapped anchor"))
                    continue
                anchor = direct_anchor(np,pc,api,train,camera,connection,connection,first.image_id,
                    [v for v in views.values() if v.image_id not in (first.image_id,target.image_id)])
                if anchor is None:
                    reports.append(dict(target=target.name,passed=False,reason="No direct anchor"))
                    continue
                inputs = [args.prepared/"images"/n for n in names]
                require(all(digest(p)==hashes[n] for p,n in zip(inputs,names)), "Train image content")
                def truth(key,pose,quality,uv,xyz,ids):
                    if pose is None:
                        return None
                    mask = inliers(np,pc,api,camera,pose,quality,uv,xyz)
                    m, g = pose.matrix(), target.cam_from_world().matrix()
                    t = m[:,:3]@g[:,:3].T
                    angle = math.degrees(math.acos(float(np.clip((np.trace(t)-1)/2,-1,1))))
                    center = float(np.linalg.norm(-m[:,:3].T@m[:,3]-target.projection_center())/diameter)
                    q = xyz[mask]@g[:,:3].T+g[:,3]
                    err = np.linalg.norm(uv[mask]-(q[:,:2]/q[:,2,None]*np.array(k[:2])+k[2:]),axis=1)
                    agreement = float(np.mean((err<=8)&(q[:,2]>0)))
                    return dict(angle_deg=angle,relative_center=center,true_projection_agreement=agreement,
                                passed=bool(angle<=2 and center<=.01 and agreement>=.9))
                start,end=(manifest["photos"][name]["source_frame"] for name in names)
                images=((names[-1] if i==end else None,pixels(decoded[i])) for i in range(start,end+1))
                _,pose,quality,sanity = propagate(cv,np,camera,api,images,anchor,truth)[0]
                reports.append(dict(target=target.name,anchor=first.name,pose=pose is not None,
                                    quality=quality,sanity=sanity,passed=bool(sanity and sanity["passed"])))
                print(reports[-1],flush=True)
        good = sum(x["passed"] for x in reports)
        write_stage(args.out/"report.json",status="PASS",stage="validate",script=digest(Path(__file__)),
                    map=args.map_sha,controls=CONTROLS,total=12,accepted=good,required=MIN_TEMPORAL_CONTROLS,
                    approved=good>=MIN_TEMPORAL_CONTROLS and all(not x.get("pose") or x["passed"] for x in reports),
                    trials=reports,transport="near-adjacent-native-frames",decoded=args.decoded_sha,training_use=False,gpu=False,evaluation=None)
        return

    control=receipt(args.validation,args.validation_sha)
    require(control["approved"] and control["stage"]=="validate" and control["controls"]==CONTROLS and
            control["map"]==args.map_sha and control["script"]==digest(Path(__file__)) and
            control["evaluation"] is None and control["total"]==12,"Need accepted temporal controls")
    prior=receipt(args.prior,DIRECT)
    ev=receipt(args.evaluation,previous.EVAL)
    require(prior["evaluation"]==previous.EVAL and prior["validation"]==CONTROLS and
            prior["map"]==args.map_sha and prior["script"]==SOURCE and len(prior["accepted"])==1 and
            len(prior["rejected"])==23 and prior["size"]==previous.SIZE, "Direct localization provenance")
    require(digest(args.video)==ev["video_sha256"] and digest(args.ffmpeg)==ev["ffmpeg"], "Exact capture and decoder")
    anchor_row=prior["accepted"][0]
    direct_db=args.prior/"evaluation.db"
    require(digest(direct_db)==prior["eval_db"], "Original evaluation features")
    with closing(api.open_db(db)) as refs, closing(api.open_db(direct_db)) as queries:
        qid=api.database_records(queries)[anchor_row["name"]][0]
        anchor=direct_anchor(np,pc,api,train,camera,refs,queries,qid,list(views.values()))
    require(anchor is not None and np.allclose(anchor[0].matrix(),anchor_row["w2c"],atol=1e-9,rtol=0)
            and anchor[1]==anchor_row["quality"], "Direct pose repeat")
    anchor_frame=anchor_row["source_frame"]
    eligible={r["source_frame"]:r for r in prior["rejected"] if abs(r["source_frame"]-anchor_frame)<=WINDOW}
    lo,hi=min([anchor_frame,*eligible]),max([anchor_frame,*eligible])
    extract=args.out/"tracking-only"
    extract.mkdir(mode=0o700)
    transform=f"select=between(n\\,{lo}\\,{hi}),scale="+ev["transform"].split(",scale=",1)[1]
    cmd=[str(args.ffmpeg),"-nostdin","-hide_banner","-loglevel","error","-threads","1","-i",str(args.video),
         "-map","0:v:0","-an","-sn","-dn","-filter_threads","1","-vf",transform,"-fps_mode","passthrough",
         "-c:v","mjpeg","-threads","1","-q:v","2","-map_metadata","-1","-n",str(extract/"Track_%04d.jpg")]
    subprocess.run(cmd,check=True,timeout=180)
    paths=dict(zip(range(lo,hi+1),sorted(extract.glob("Track_*.jpg")),strict=True))
    for r in [anchor_row,*eligible.values()]:
        require(digest(paths[r["source_frame"]])==r["sha256"]==ev["photos"][r["name"]]["sha256"],
                "Byte identity at scored frames")
    accepted=[anchor_row]
    recovered=set()
    attempts=[]
    for direction,end in [(-1,lo),(1,hi)]:
        if end==anchor_frame:
            continue
        images=((eligible.get(i,{}).get("name"),pixels(paths[i])) for i in
                range(anchor_frame,end+direction,direction))
        for name,pose,quality,_ in propagate(cv,np,camera,api,images,anchor,lambda *unused:None):
            attempts.append(dict(name=name,quality=quality,accepted=pose is not None))
            if pose is not None:
                accepted.append(dict(name=name,**ev["photos"][name],quality=quality,
                                     w2c=pose.matrix().tolist(),method="temporal-fixed-anchor"))
                recovered.add(name)
    rejected=[r for r in prior["rejected"] if r["name"] not in recovered]
    require(len(accepted)+len(rejected)==24 and camera.params.tolist()==k and
            digest(args.video)==ev["video_sha256"],"Scope and calibration")
    write_stage(args.out/"report.json",status="PASS",stage="localize",script=digest(Path(__file__)),
                map=args.map_sha,validation=args.validation_sha,prior=DIRECT,evaluation=previous.EVAL,
                size=previous.SIZE,intrinsics=k,total=24,accepted=accepted,rejected=rejected,
                attempts=attempts,intermediate_frames=len(paths)-len(eligible)-1,
                training_use=False,gpu=False)


if __name__ == "__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage",choices=("validate","localize"))
    for name in ("controls","mapping","match","wheel","out","prepared","validation","evaluation","prior","video","ffmpeg","train-manifest","decoded","decoded-manifest"):
        cli.add_argument("--"+name,type=Path,required=name in ("controls","mapping","match","wheel","out"))
    cli.add_argument("--map-sha",required=True)
    cli.add_argument("--validation-sha")
    cli.add_argument("--decoded-sha")
    main(cli.parse_args())
