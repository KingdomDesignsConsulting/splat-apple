"""Recover weak Living Room camera matches using a bounded query-only SIFT arm."""
import argparse
from contextlib import closing
import json
import math
import os
from pathlib import Path
import signal
import time

import living668 as prior
from living668 import digest, receipt, require, write_stage

SOURCE = "46381f169280712e6b43e54c24e457cf26cc9dbe828290638206a5f667282311"
CONTROLS = "45a245761a7343c42f76ab199313d6c8411fc7390d63aa70d4a81acf0b88b8df"
DIRECT = "633b3e378ff72f3c1ed8975e4a00a4de35b1f1e84765fecb5f86a89e591dbdb2"
OPTIONS = {"max_image_size": 2400, "max_features": 6144, "peak_threshold": .004}


def extract(pc, folder, names, camera, out):
    options = pc.FeatureExtractionOptions(max_image_size=OPTIONS["max_image_size"], num_threads=1, use_gpu=False)
    options.sift.max_num_features = OPTIONS["max_features"]
    options.sift.peak_threshold = OPTIONS["peak_threshold"]
    reader = pc.ImageReaderOptions(camera_model="PINHOLE",
        camera_params=",".join(format(v, ".17g") for v in camera.params))
    pc.extract_features(str(out), str(folder), image_names=names, camera_mode=pc.CameraMode.SINGLE,
        camera_model="PINHOLE", reader_options=reader, extraction_options=options, device=pc.Device.cpu)


def verify_pose(np, pc, api, camera, view, pose, quality, xy, xyz, diameter):
    opts = pc.AbsolutePoseEstimationOptions()
    opts.ransac.max_error = api.MAX_ERROR
    opts.ransac.random_seed = api.SEED
    fit = pc.estimate_and_refine_absolute_pose(xy, xyz, camera, opts, pc.AbsolutePoseRefinementOptions())
    require(fit is not None and np.allclose(fit["cam_from_world"].matrix(), pose.matrix(), atol=1e-9, rtol=0),
            "Repeat fitted pose")
    keep = np.asarray(fit["inlier_mask"], dtype=bool)
    require(int(keep.sum()) == quality["inliers"], "Repeat fitted inliers")
    known = view.cam_from_world().matrix()
    p = xyz[keep] @ known[:, :3].T + known[:, 3]
    positive = p[:, 2] > 0
    expected = p[positive, :2] / p[positive, 2, None] * camera.params[:2] + camera.params[2:]
    agree = int((np.linalg.norm(xy[keep][positive] - expected, axis=1) <= api.MAX_ERROR).sum()) / int(keep.sum())
    actual = pose.matrix()
    relative = actual[:, :3] @ known[:, :3].T
    angle = math.degrees(math.acos(float(np.clip((np.trace(relative) - 1) / 2, -1, 1))))
    offset = float(np.linalg.norm(-actual[:, :3].T @ actual[:, 3] - view.projection_center()) / diameter)
    return dict(true_projection_agreement=agree, angle_deg=angle, relative_center=offset,
                passed=bool(agree >= .9 and angle <= 2 and offset <= .01))


def main(args):
    os.umask(0o077)
    signal.alarm(240)
    start = time.monotonic()
    require(all(os.environ.get(k) == "1" for k in prior.THREADS), "Single CPU limit")
    require(digest(Path(prior.__file__)) == SOURCE and digest(Path(prior.base.__file__)) == prior.BASE,
            "Prior sources")
    prior.base.authenticate_pycolmap(args.wheel)
    import numpy as np
    import pycolmap as pc
    import localize_phase326_room_dev as api
    for k in prior.THREADS:
        os.environ[k] = "1"
    require(digest(Path(api.__file__)) == prior.LOCAL and pc.__version__ == "3.13.0" and not pc.has_cuda,
            "Exact CPU runtime and helper")
    pc.set_random_seed(326)
    direct_control = receipt(args.controls, CONTROLS)
    require(direct_control["stage"] == "validate" and direct_control["approved"] and
            direct_control["map"] == args.map_sha and direct_control["script"] == SOURCE and
            len(direct_control["accepted"]) == 9 and all(r["sanity"]["passed"] for r in direct_control["accepted"]),
            "Direct controls")
    train_args = argparse.Namespace(**vars(args))
    train_args.stage = "validate"
    train_args.evaluation = train_args.validation = None
    model, db, _, _, _ = prior.freeze(train_args)
    prior.limit(args.out.parent)
    args.out.mkdir(mode=0o700)
    train = pc.Reconstruction(str(model))
    k = direct_control["intrinsics"]
    require(train.num_reg_images() == 250 and train.cameras[1].params.tolist() == k, "Map and lens")
    camera = pc.Camera(model="PINHOLE", width=3840, height=2160, params=k)
    views = {image.name: image for image in train.images.values()}
    training = args.stage == "validate"
    if training:
        require(args.evaluation is None and args.validation is None and args.prior is None, "Train-only controls")
        prepared = receipt(args.prepared, prior.PREP)
        staged = args.prepared / "staged.json"
        require(digest(staged) == prepared["staged"] and not prepared["test_reads"], "Training pixels pin")
        seal = {r["name"]: r for r in json.loads(staged.read_bytes())["training_views"]}
        folder = args.prepared / "images"
        direct = direct_control
        diameter = float(np.linalg.norm(np.ptp([v.projection_center() for v in views.values()], axis=0)))
        require(diameter > 0, "Known camera extent")
    else:
        control = receipt(args.validation, args.validation_sha)
        require(control["stage"] == "validate" and control["approved"] and control["controls"] == CONTROLS
                and control["map"] == args.map_sha and control["script"] == digest(Path(__file__))
                and control["evaluation"] is None and control["total"] == 12, "Need frozen enhanced-query controls")
        direct = receipt(args.prior, DIRECT)
        require(direct["evaluation"] == prior.EVAL and direct["validation"] == CONTROLS and
                direct["map"] == args.map_sha and direct["script"] == SOURCE and len(direct["accepted"]) == 1 and
                len(direct["rejected"]) == 23, "Direct flythrough receipt")
        ev = receipt(args.evaluation, prior.EVAL)
        require(ev["eval_only"] and not ev["training_use"] and ev["size"] == prior.SIZE, "Held-out scope")
        seal = ev["photos"]
        folder = args.evaluation / "eval-only"
    candidates = {r["name"]: r for r in direct["rejected"]}
    require(all(digest(folder / n) == seal[n]["sha256"] for n in candidates), "Pinned query pixels")
    enhanced = args.out / "enhanced.db"
    extract(pc, folder, sorted(candidates), camera, enhanced)
    accepted = list(direct["accepted"])
    rejected, attempts = [], []
    with closing(api.open_db(db)) as refs, closing(api.open_db(enhanced)) as queries:
        records = api.database_records(queries)
        require(set(records) == set(candidates), "Query identity")
        for name in sorted(candidates):
            prior.limit(args.out)
            qid = records[name][0]
            xy = api.table_array(queries, "keypoints", qid, np.float32, {2, 4, 6})[:, :2]
            desc = api.table_array(queries, "descriptors", qid, np.uint8, {128})
            pool = [view for view in views.values() if view.name != name]
            require(len(pool) == (249 if training else 250), "Self exclusion")
            hypotheses, stats = prior.correspondences(api, refs, desc, pool)
            pose, quality, pairs, uv, xyz, proof = prior.choose_pose(np, api, train, camera, xy, hypotheses)
            require(camera.params.tolist() == k, "Known calibration")
            attempt = dict(name=name, quality=quality, matches=stats, selection=proof, pose=pose is not None)
            if pose is None:
                rejected.append(candidates[name])
            else:
                row = dict(name=name, quality=quality, w2c=pose.matrix().tolist(), method="enhanced-query")
                if training:
                    attempt["sanity"] = verify_pose(np, pc, api, camera, views[name], pose, quality, uv, xyz, diameter)
                    row["sanity"] = attempt["sanity"]
                else:
                    row.update(seal[name])
                accepted.append(row)
            attempts.append(attempt)
    total = len(accepted) + len(rejected)
    require(total == (12 if training else 24), "Complete frozen partition")
    require(all(digest(folder / n) == seal[n]["sha256"] for n in candidates), "Query pixels unchanged")
    write_stage(args.out / "report.json", status="PASS", stage=args.stage, script=digest(Path(__file__)),
        controls=CONTROLS, validation=args.validation_sha, evaluation=None if training else prior.EVAL,
        approved=(len(accepted)>=10 and all(row["sanity"]["passed"] for row in accepted)) if training else None,
        total=total, size=prior.SIZE, intrinsics=k, map=args.map_sha, options=OPTIONS, accepted=accepted,
        rejected=rejected, attempts=attempts, training_use=False, gpu=False, elapsed=time.monotonic() - start)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("validate", "localize"))
    for key in ("controls", "mapping", "match", "wheel", "out", "prepared", "prior", "evaluation", "validation"):
        cli.add_argument("--"+key, type=Path, required=key in ("controls", "mapping", "match", "wheel", "out"))
    cli.add_argument("--map-sha", required=True)
    cli.add_argument("--validation-sha")
    main(cli.parse_args())
