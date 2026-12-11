"""Try a bounded training-camera pose prior for Room development rank 194."""

import argparse
from contextlib import closing
from hashlib import sha256
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import localize_phase391_room_dev as primary
import localize_phase391c_room_dev as earlier

legacy, require, np = primary.legacy, primary.require, primary.np
PARENT_SHA = "25bc9e99efd0926f7d4b0462f654f54a87cba52df3742499125a2ad04eee5633"
PARENT_SOURCE_SHA = "083bc39bde3a9222d31ca88ca0f37f862cf551cec5ca64f19f5984e9150813ff"
QUERY_RANK = 194
CENTER_FRACTION = .001
TEMPORAL_COUNTS = (48, 36)
POLICY = dict(lowe_ratio=.80, minimum_votes=4, winner_margin=2)
POOL_SHA = ["1de1701a138567303a93fda1fa64781cce6e5839518eda5ba13691f3245c527b",
            "d3d7f4892c574f843332e95c1095302d200af5b1032e2ab3dce0f7cc1291c9e5"]


def center(matrix):
    return -matrix[:, :3].T @ matrix[:, 3]


def rotation_angle(left, right):
    cosine = (np.trace(left[:, :3] @ right[:, :3].T) - 1) / 2
    return float(np.arccos(np.clip(cosine, -1, 1)))


def bracket_pose(rank, cameras, positions):
    before = max((name for name in cameras if positions[name] < rank), key=positions.get)
    after = min((name for name in cameras if positions[name] > rank), key=positions.get)
    weight = (rank - positions[before]) / (positions[after] - positions[before])
    left, right = cameras[before], cameras[after]
    mixed = (1-weight)*left[:, :3] + weight*right[:, :3]
    left_vec, _, right_vec = np.linalg.svd(mixed)
    orientation = np.sign(np.linalg.det(left_vec @ right_vec))
    rotation = left_vec @ np.diag([1., 1., orientation]) @ right_vec
    origin = (1-weight)*center(left) + weight*center(right)
    return np.column_stack((rotation, -rotation @ origin)), [positions[before], positions[after]]


def source_pools(query, by_name, positions, parent_neighbors):
    rank = positions[query]
    temporal = sorted(by_name, key=lambda name: (abs(positions[name]-rank), name))[:earlier.NEIGHBORS]
    require(temporal == parent_neighbors and len(set(temporal)) == earlier.NEIGHBORS,
            "Phase 391C temporal support differs from the fixed training map")
    matrices = {name: image.cam_from_world().matrix() for name, image in by_name.items()}
    proxy, bracket = bracket_pose(rank, matrices, positions)
    origin = center(proxy)
    distances = {name: np.linalg.norm(center(matrix)-origin) for name, matrix in matrices.items()}
    radius = float(np.median(list(distances.values()))) * CENTER_FRACTION
    require(np.isfinite(radius) and radius > 0, "No positive training-map scale")
    outside = sorted((name for name in set(matrices)-set(temporal) if distances[name] <= radius),
                     key=lambda name: (round(rotation_angle(proxy, matrices[name]), 12),
                                       abs(positions[name]-rank), name))
    require(len(outside) >= earlier.NEIGHBORS-min(TEMPORAL_COUNTS),
            "Insufficient independent training-view candidates in the fixed radius")
    pools = [temporal[:count] + outside[:earlier.NEIGHBORS-count] for count in TEMPORAL_COUNTS]
    require(all(len(pool) == len(set(pool)) == earlier.NEIGHBORS for pool in pools), "Wrong source-pool size")
    pool_sha = [sha256(json.dumps([positions[name] for name in pool],
                                  separators=(",", ":")).encode()).hexdigest() for pool in pools]
    require(bracket == [193, 195] and len(outside) == 50 and pool_sha == POOL_SHA,
            "Training-only bracket or ordered source-pool identity differs")
    return pools, dict(training_bracket_ranks=bracket, center_radius=radius,
                       eligible_external_cameras=len(outside), pool_rank_sha256=pool_sha)


def bind(work, manifest, wheel, parent_path):
    primary.identify(Path(earlier.__file__), PARENT_SOURCE_SHA)
    primary.identify(Path(primary.__file__), earlier.earlier.PARENT_SOURCE_SHA)
    primary.identify(Path(earlier.earlier.__file__), earlier.PARENT_SOURCE_SHA)
    primary.identify(parent_path, PARENT_SHA)
    primary.identify(wheel, legacy.WHEEL_SHA)
    require(primary.pycolmap.__version__ == "3.13.0" and np.__version__ == "2.4.6",
            "Expected pinned CPU PyCOLMAP and NumPy")
    binary = Path(primary.pycolmap._core.__file__)
    with ZipFile(wheel) as archive:
        require(sha256(archive.read("pycolmap/"+binary.name)).hexdigest() == primary.digest(binary),
                "Imported PyCOLMAP extension differs from pinned wheel")
    model, frozen, roles, positions, registered, _, provenance = primary.frozen_inputs(work, manifest)
    parent = primary.read(parent_path)
    require(parent["phase"] == 391 and parent["attempt"] == "targeted_matching" and parent["status"] == "FAIL" and
            len(parent["poses"]) == 13 and len(parent["rejected"]) == 2 and
            sorted(parent["poses"].keys() | parent["rejected"].keys()) == roles["dev"] and
            {positions[name] for name in parent["rejected"]} == {194, 300} and
            parent["map_files_sha256"] == provenance["original_map_sha256"] and
            parent["database_sha256"] == provenance["db_sha256_after_mapping"] and
            parent["dev_reads"] == 2 and parent["cumulative_dev_reads"] == 20 and
            parent["source_train_reads"] == parent["final_reads"] == 0 and parent["final_roles_sealed"] == 41,
            "Frozen 13/15 Phase 391C receipt differs")
    query = next(name for name in parent["rejected"] if positions[name] == QUERY_RANK)
    reconstruction = primary.pycolmap.Reconstruction(str(model))
    by_name = {image.name: image for image in reconstruction.images.values()}
    require(sorted(by_name) == registered, "Unexpected training map registration")
    pools, plan = source_pools(query, by_name, positions, parent["rejected"][query]["neighbors"])
    return frozen, roles, registered, provenance, parent, query, reconstruction, by_name, pools, plan


def attempt_pools(train_db, reconstruction, camera, by_name, pools, private_output, keys, descriptors, inherited):
    attempts = []
    cells = earlier.query_cells(keys)
    for index, pool in enumerate(pools, start=1):
        temporal = TEMPORAL_COUNTS[index-1]
        policy = dict(POLICY, temporal_sources=temporal, external_sources=earlier.NEIGHBORS-temporal)
        votes = earlier.accumulate_votes(train_db, descriptors, [by_name[name] for name in pool], cells, policy)
        pairs = earlier.select_pairs(votes, cells, policy)
        xy = np.array([keys[q, :2] for q, _ in pairs], dtype=np.float64).reshape(-1, 2)
        xyz = np.array([reconstruction.points3D[point].xyz for _, point in pairs], dtype=np.float64).reshape(-1, 3)
        pose, quality, raw = earlier.evaluate(camera, xy, xyz)
        require(quality["matches"] == len(pairs), "Pre-PnP denominator changed")
        audit = earlier.record_attempt(private_output, QUERY_RANK, index, policy, pairs, votes,
                                       cells, xy, xyz, camera.params, quality, raw, pose is not None)
        attempts.append(dict(audit, neighbors=pool))
        result = dict(inherited, intrinsics=camera.params.tolist(), quality=quality, neighbors=pool)
        if pose is not None:
            quaternion = np.asarray(pose.rotation.quat)
            if quaternion[3] < 0:
                quaternion = -quaternion
            result.update(qvec=quaternion[[3, 0, 1, 2]].tolist(), tvec=np.asarray(pose.translation).tolist())
            return result, attempts, True
    return result, attempts, False


def run(work, images, parent_path, private_output, inputs):
    frozen, roles, registered, provenance, parent, query, reconstruction, by_name, pools, plan = inputs
    database = work / "training.db"
    try:
        with closing(legacy.open_db(database)) as train_db, TemporaryDirectory(prefix="phase396-room-") as temporary:
            camera, audit = primary.audit_geometry(reconstruction, train_db, roles["train"], registered,
                                                    provenance["count_contract"])
            require(audit == parent["map_audit"], "Training map audit differs")
            scratch = Path(temporary)
            staged, db_path = scratch / "dev", scratch / "dev.db"
            staged.mkdir()
            private_output.mkdir(mode=0o700)
            hashes = primary.stage_development(images, staged, [query])
            require(hashes == {query: parent["rejected"][query]["sha256"]}, "Rank 194 source bytes differ")
            legacy.extract_dev(staged, db_path, [query], camera)
            with closing(legacy.open_db(db_path)) as dev_db:
                entries = legacy.database_records(dev_db)
                require(list(entries) == [query], "CPU extraction left the rank 194 cohort")
                image_id, camera_id = entries[query]
                size = dev_db.execute("select width, height from cameras where camera_id=?", (camera_id,)).fetchone()
                require(size == primary.SIZE, "Unexpected rank 194 image raster")
                keys = legacy.table_array(dev_db, "keypoints", image_id, "<f4", {2, 4, 6})
                descriptors = legacy.table_array(dev_db, "descriptors", image_id, np.uint8, {128})
                require(len(keys) == len(descriptors), "Feature rows differ")
                result, attempts, accepted = attempt_pools(train_db, reconstruction, camera, by_name,
                                                          pools, private_output, keys, descriptors,
                                                          parent["rejected"][query])
    finally:
        for path, expected in frozen.items():
            primary.identify(path, expected)
        primary.identify(parent_path, PARENT_SHA)
        wal = database.with_name(database.name+"-wal")
        require(not wal.exists() or wal.stat().st_size == 0, "Frozen database gained WAL bytes")
    poses, rejected = dict(parent["poses"]), dict(parent["rejected"])
    if accepted:
        poses[query] = result
        rejected.pop(query)
    else:
        rejected[query] = result
    require(poses.keys().isdisjoint(rejected) and sorted(poses.keys() | rejected.keys()) == roles["dev"] and
            all(poses[name] == row for name, row in parent["poses"].items()) and
            all(rejected[name] == row for name, row in parent["rejected"].items() if name != query),
            "An untouched Room pose row changed")
    return dict(parent, phase=396, status="FAIL", attempt="training_pose_pool", poses=poses, rejected=rejected,
                phase396_rank194_attempts=attempts, phase396_training_source_plan=plan, phase396_rank194_pass=accepted,
                parent_localization_sha256=PARENT_SHA, parent_localizer_sha256=PARENT_SOURCE_SHA,
                fresh_gate_rows=1, dev_reads=1, cumulative_dev_reads=parent["cumulative_dev_reads"]+1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("work", "manifest", "wheel", "parent"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument("--images", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    inputs = bind(args.work, args.manifest, args.wheel, args.parent)
    if args.preflight_only:
        require(args.images is None and args.out is None, "Preflight accepts no image or output directory")
        print(json.dumps(inputs[-1], sort_keys=True, allow_nan=False))
        return 0
    require(args.images is not None and args.out is not None, "Attempt requires fresh output and source image paths")
    evidence = args.out.with_name(args.out.stem+"_artifacts")
    require(not os.path.lexists(args.out) and not os.path.lexists(evidence), "Use fresh Phase 396 output paths")
    result = run(args.work, args.images, args.parent, evidence, inputs)
    with args.out.open("x") as stream:
        json.dump(result, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
    return int(not result["phase396_rank194_pass"])


if __name__ == "__main__":
    raise SystemExit(main())
