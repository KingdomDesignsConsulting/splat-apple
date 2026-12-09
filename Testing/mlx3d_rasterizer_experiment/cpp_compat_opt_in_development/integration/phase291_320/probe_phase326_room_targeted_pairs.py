"""Test one frozen train-only correspondence bridge before any new Room mapper."""

import argparse
from collections import defaultdict
from contextlib import closing
import json
import os
from pathlib import Path
import shutil
import sqlite3
from time import perf_counter

import run_phase326_room_train_map as original
from merge_phase326_room_submaps import authenticate_source, reprojection
from repair_phase326_room_overlap24 import INITIAL_MUTATED_DB_SHA256, feature_digest, require_empty_wal, retained_pairs


GAP = 12
MISSING = ("DSCF4973.JPG", "DSCF4974.JPG", "DSCF4975.JPG", "DSCF4976.JPG")
PAIR_FACTOR = original.PAIR_FACTOR
MIN_CORRESPONDENCES = 50
MIN_INLIERS = 30
MIN_FRACTION = .50
MIN_ANCHORS = 2
MAX_ERROR = 4.0
REPAIR_FAILURE_PINS = {
    "overlap": ("5d8d7a6d9e04eff51f5ce838e8d0e4e9445d9ba6b7e103a28362c81377f91571",
                "ae3a2e5ed6e15f2556444b9c5313c0afe0d1e0fe8c514254490cd95d5c1c32f1"),
    "alignment": ("8f3d3411549fe4c000e516f17c7351e0568eb8ea8071f2b980dc5a3ec51670e7",
                  "a0c7d196b0c2678a5bd17b26acca2743d299a805311e8a489ad1d5ab3cdae25d"),
}
require = original.require
digest = original.digest


def readonly(path):
    return closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro&immutable=1", uri=True))


def pair_plan(database, primary, names):
    registered = set(primary.reg_image_ids())
    with readonly(database) as db:
        rows = list(db.execute("SELECT image_id, name FROM images ORDER BY name"))
        existing = {row[0] for row in db.execute("SELECT pair_id FROM two_view_geometries")}
    require(len(registered) == 251 and [name for _, name in rows] == names
            and tuple(name for i, name in rows if i not in registered) == MISSING,
            "Original training-only cohort or missing targets differ")
    pair_ids = set()
    selected = set()
    for position, (target, _) in enumerate(rows):
        if target in registered:
            continue
        for anchor, _ in rows[max(position - GAP, 0):position + GAP + 1]:
            if anchor not in registered:
                continue
            a, b = sorted((target, anchor))
            pair = a * PAIR_FACTOR + b
            if pair not in existing:
                pair_ids.add(pair)
                selected.update((target, anchor))
    require(len(pair_ids) == 31 and len(selected) == 16, "Unexpected bounded pairing plan")
    return sorted(pair_ids), sorted(selected), dict(rows), registered


def create_subset(source, destination, selected):
    """Stage existing feature rows in an isolated, 16-image SQLite copy."""
    shutil.copyfile(source, destination)
    require(digest(destination) == INITIAL_MUTATED_DB_SHA256, "Subset source copy differs")
    mark = ",".join("?" for _ in selected)
    with closing(sqlite3.connect(destination)) as db, db:
        db.execute("PRAGMA foreign_keys = ON")
        require(all(frame == image for frame, image in db.execute("SELECT frame_id, data_id FROM frame_data")),
                "Initial frame/image IDs differ")
        db.execute("DELETE FROM matches")
        db.execute("DELETE FROM two_view_geometries")
        db.execute(f"DELETE FROM frames WHERE frame_id NOT IN ({mark})", selected)
        db.execute(f"DELETE FROM images WHERE image_id NOT IN ({mark})", selected)
        require(not list(db.execute("PRAGMA foreign_key_check")), "Invalid 16-image SQLite dependency")
    require_empty_wal(destination)
    validate_subset(source, destination, selected)


def validate_subset(source, subset, selected):
    with readonly(source) as old, readonly(subset) as new:
        for table in ("images", "keypoints", "descriptors"):
            rows = list(new.execute(f"SELECT * FROM {table} ORDER BY image_id"))
            require([row[0] for row in rows] == selected, "Unexpected image or missing subset features")
            for row in rows:
                expected = old.execute(f"SELECT * FROM {table} WHERE image_id = ?", (row[0],)).fetchone()
                require(row == expected, "Feature, descriptor or image identity changed")


def correspondences(np, primary, input_db, matched_db, pair_ids, registered):
    """Use only unique new-pair claims on frozen primary training landmarks."""
    claims = defaultdict(lambda: defaultdict(lambda: defaultdict(set)))
    validated_anchors = set()
    with readonly(matched_db) as new:
        observed = {
            row[0]: row[1:] for row in new.execute("SELECT pair_id, rows, cols, data FROM two_view_geometries")
        }
    with readonly(input_db) as old:
        for pair in pair_ids:
            count, cols, blob = observed[pair]
            if count == 0:
                continue
            require(cols == 2 and len(blob) == count * 8, "Invalid stored inlier matches")
            columns = np.frombuffer(blob, dtype="<u4").reshape(count, 2)
            a, b = divmod(pair, PAIR_FACTOR)
            target, anchor = (b, a) if a in registered else (a, b)
            require(target not in registered and anchor in registered, "Pair enters the wrong feature group")
            target_rows, = old.execute("SELECT rows FROM keypoints WHERE image_id = ?", (target,)).fetchone()
            anchor_frame = primary.image(anchor)
            if anchor not in validated_anchors:
                n, d, payload = old.execute(
                    "SELECT rows, cols, data FROM keypoints WHERE image_id = ?", (anchor,)
                ).fetchone()
                require(n == anchor_frame.num_points2D() and d >= 2 and len(payload) == n * d * 4
                        and np.array_equal(np.frombuffer(payload, dtype="<f4").reshape(n, d)[:, :2],
                                           np.asarray([p.xy for p in anchor_frame.points2D])),
                        "Primary map observation indices differ from original feature bytes")
                validated_anchors.add(anchor)
            for target_idx, anchor_idx in columns if target == a else columns[:, ::-1]:
                require(target_idx < target_rows and anchor_idx < anchor_frame.num_points2D(),
                        "New inlier has invalid feature index")
                reference = anchor_frame.point2D(int(anchor_idx))
                if reference.has_point3D():
                    claims[target][int(target_idx)][reference.point3D_id].add(anchor)
    return claims, {pair: observed[pair][0] for pair in pair_ids}


def assess(np, pc, model, camera, database, target, claims, name):
    # A target feature with conflicting point IDs and a point referenced by
    # multiple target features do not produce independent correspondences.
    by_point = defaultdict(list)
    for feature, point_options in claims.items():
        if len(point_options) == 1:
            (point_id, anchors), = point_options.items()
            by_point[point_id].append((feature, anchors))
    matches = sorted((rows[0][0], point, rows[0][1]) for point, rows in by_point.items() if len(rows) == 1)
    count = len(matches)
    result = dict(name=name, unique_correspondences=count, raw_target_claims=len(claims),
                  correspondence_anchors=len({anchor for _, _, ids in matches for anchor in ids}),
                  ransac_inliers=0, inlier_fraction=0., positive_depth=False, p95_pixels=None,
                  inlier_anchors=0, passed=False)
    if count < MIN_CORRESPONDENCES or result["correspondence_anchors"] < MIN_ANCHORS:
        return result
    with readonly(database) as db:
        rows, cols, blob = db.execute("SELECT rows, cols, data FROM keypoints WHERE image_id = ?", (target,)).fetchone()
    require(cols >= 2 and len(blob) == rows * cols * 4, "Invalid training keypoint record")
    points2D = np.frombuffer(blob, dtype="<f4").reshape(rows, cols)
    xy = np.array([points2D[feature, :2] for feature, _, _ in matches], dtype=np.float64)
    xyz = np.array([model.point3D(point).xyz for _, point, _ in matches], dtype=np.float64)
    options = pc.AbsolutePoseEstimationOptions(estimate_focal_length=False)
    options.ransac.max_error = MAX_ERROR
    options.ransac.min_inlier_ratio = MIN_FRACTION
    options.ransac.random_seed = original.SEED
    refiner = pc.AbsolutePoseRefinementOptions(max_num_iterations=50, refine_focal_length=False,
                                              refine_extra_params=False)
    pose = pc.estimate_and_refine_absolute_pose(xy, xyz, camera, options, refiner)
    if pose is None:
        return result
    mask = np.asarray(pose["inlier_mask"], dtype=bool)
    require(mask.shape == (count,), "Unexpected LO-RANSAC inlier dimensions")
    errors, positive = reprojection(np, pose["cam_from_world"].matrix(), camera.params, xyz, xy)
    inliers = int(mask.sum())
    fraction = inliers / count
    depth_ok = bool(inliers and positive[mask].all())
    p95 = float(np.quantile(errors[mask], .95)) if inliers else None
    anchors = len({anchor for entry, used in zip(matches, mask, strict=True) if used for anchor in entry[2]})
    passed = (inliers >= MIN_INLIERS and fraction >= MIN_FRACTION and depth_ok
              and p95 is not None and p95 <= MAX_ERROR and anchors >= MIN_ANCHORS)
    result.update(ransac_inliers=inliers, inlier_fraction=fraction, positive_depth=depth_ok,
                  p95_pixels=p95, inlier_anchors=anchors, passed=passed)
    return result


def combined_db(initial, subset, destination, pairs, names, feature_sha):
    shutil.copyfile(initial, destination)
    require(digest(destination) == INITIAL_MUTATED_DB_SHA256, "Full train database copy differs")
    with readonly(subset) as source, closing(sqlite3.connect(destination)) as target, target:
        for table in ("matches", "two_view_geometries"):
            for pair in pairs:
                row = source.execute(f"SELECT * FROM {table} WHERE pair_id=?", (pair,)).fetchone()
                require(row is not None, "A requested repair pair was not recorded")
                target.execute(f"INSERT INTO {table} VALUES ({','.join('?' for _ in row)})", row)
    require_empty_wal(destination)
    require(retained_pairs(initial, destination) == {"matches": 1785, "two_view_geometries": 1785}
            and feature_digest(destination) == feature_sha, "Original complete DB inputs changed")
    return original.database_inventory(destination, names)


def run(args):
    started = perf_counter()
    os.environ["OMP_NUM_THREADS"] = str(original.THREADS)
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
    original.authenticate_pycolmap(args.wheel)
    import numpy as np
    import pycolmap as pc

    initial = args.original_run / "training.db"
    proof = authenticate_source(args.original_run)
    for name, attempt in (("overlap", args.overlap_attempt), ("alignment", args.alignment_attempt)):
        log_sha, fail_sha = REPAIR_FAILURE_PINS[name]
        require(digest(attempt.with_suffix(".log")) == log_sha and digest(attempt / "failure.json") == fail_sha,
                "Earlier repair attempt differs")
    names = original.split(args.manifest)
    primary = pc.Reconstruction(str(args.original_run / "models" / "0"))
    pairs, selected, id_names, registered = pair_plan(initial, primary, names)
    features = feature_digest(initial)
    args.out.mkdir()
    stage = "protocol"
    try:
        original.write_stage(args.out / "protocol.json", phase=326, method="targeted-train-only-features",
                             runner_sha256=digest(Path(__file__)), phase325_manifest_sha256=original.MANIFEST_SHA256,
                             original_header_proof=proof, earlier_repair_pins=REPAIR_FAILURE_PINS,
                             wheel_sha256=original.WHEEL_SHA256, feature_hashes=features,
                             pairing_rows=[dict(pair_id=p, views=[id_names[i] for i in divmod(p, PAIR_FACTOR)])
                                           for p in pairs],
                             subset_images=[id_names[i] for i in selected], cpu_threads=original.THREADS,
                             seed=original.SEED, min_unique=MIN_CORRESPONDENCES, min_inliers=MIN_INLIERS,
                             min_inlier_fraction=MIN_FRACTION, min_anchors=MIN_ANCHORS, max_reproj_px=MAX_ERROR,
                             input_pixel_reads=0, heldout_image_reads=0, original_supplied_sparse_reads=0,
                             mapper_launched=False)
        stage = "isolated matching"
        subset = args.out / "subset.db"
        create_subset(initial, subset, selected)
        pc.set_random_seed(original.SEED)
        pc.match_exhaustive(str(subset),
                            matching_options=pc.FeatureMatchingOptions(num_threads=original.THREADS, use_gpu=False),
                            pairing_options=pc.ExhaustivePairingOptions(block_size=len(selected)),
                            device=pc.Device.cpu)
        require_empty_wal(subset)
        validate_subset(initial, subset, selected)
        stage = "fixed-map correspondence probe"
        claims, counts = correspondences(np, primary, initial, subset, pairs, registered)
        camera = next(iter(primary.cameras.values()))
        results = [assess(np, pc, primary, camera, initial, i, claims[i], name)
                   for i, name in id_names.items() if i not in registered]
        complete = all(row["passed"] for row in results)
        full_identity = None
        if complete:
            stage = "candidate matched database"
            target = args.out / "candidate-training.db"
            inventory = combined_db(initial, subset, target, pairs, names, features)
            full_identity = dict(sha256=digest(target), inventory=inventory)
        require_empty_wal(initial)
        require(digest(initial) == INITIAL_MUTATED_DB_SHA256, "Original DB changed")
        original.write_stage(args.out / "receipt.json", phase=326,
                             status="PASS_TO_MAP" if complete else "INSUFFICIENT",
                             results=results, pair_inlier_counts=counts, subset_sha256=digest(subset),
                             candidate_training_db=full_identity, heldout_image_reads=0, input_pixel_reads=0,
                             mapper_launched=False, elapsed_seconds=perf_counter() - started)
        print(f"Targeted Room support: {sum(row['passed'] for row in results)}/4 views passed.", flush=True)
        return 0 if complete else 1
    except BaseException as error:
        original.write_stage(args.out / "failure.json", phase=326, status="FAILED", stage=stage,
                             error_type=type(error).__name__, elapsed_seconds=perf_counter() - started)
        raise


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("original-run", "overlap-attempt", "alignment-attempt", "manifest", "wheel", "out"):
        cli.add_argument("--" + name, type=Path, required=True)
    return run(cli.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
