"""Resolve two Room dev rejections with fixed pre-PnP matching policies."""

import argparse
from collections import defaultdict
from contextlib import closing
from hashlib import sha256
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from zipfile import ZipFile

import localize_phase391_room_dev as primary
import localize_phase391b_room_dev as earlier

legacy, require, digest, np = primary.legacy, primary.require, primary.digest, primary.np
PARENT_SHA = "8b8d2aebb877a5687664872cac189d3a1b3c8f95c72e682b7f3bc638732fc930"
PARENT_SOURCE_SHA = "02bc3d30494017ebd10af7fb07fc632222a20d05870eeab54887f4ab0dbc2c2b"
NEIGHBORS = 72
METHODS = {
    194: (dict(method="strict-ratio-consensus", lowe_ratio=.70, minimum_votes=2, winner_margin=2),
          dict(method="stronger-consensus", lowe_ratio=.80, minimum_votes=4, winner_margin=2)),
    300: (dict(method="cell-balanced-global-mutual", lowe_ratio=.80, minimum_votes=2, cell_cap=32, cell_mutual=False),
          dict(method="cell-balanced-local-mutual", lowe_ratio=.80, minimum_votes=2, cell_cap=48, cell_mutual=True)),
}


def authenticate_parent(path, roles, positions, evidence):
    primary.identify(Path(primary.__file__), earlier.PARENT_SOURCE_SHA)
    primary.identify(Path(earlier.__file__), PARENT_SOURCE_SHA)
    primary.identify(path, PARENT_SHA)
    receipt = primary.read(path)
    accepted, rejected = receipt["poses"], receipt["rejected"]
    expected_thresholds = dict(temporal_neighbors=legacy.NEIGHBORS, lowe_ratio_squared=legacy.LOWE_RATIO_SQUARED,
                               max_error_px=legacy.MAX_ERROR, min_inliers=legacy.MIN_INLIERS,
                               min_inlier_ratio=legacy.MIN_INLIER_RATIO, min_cells=legacy.MIN_CELLS,
                               min_axis_span=legacy.MIN_AXIS_SPAN, ransac_seed=legacy.SEED)
    require(receipt["phase"] == 391 and receipt["status"] == "FAIL" and receipt["attempt"] == "ranked_fallback" and
            len(accepted) == 13 and len(rejected) == 2 and {positions[name] for name in rejected} == set(METHODS) and
            sorted(accepted.keys() | rejected.keys()) == roles["dev"] and not accepted.keys() & rejected.keys() and
            receipt["phase325_manifest_sha256"] == legacy.SPLIT_SHA and
            receipt["phase326_map_evidence_sha256"] == primary.MAP_EVIDENCE_SHA and
            receipt["phase358_provenance_sha256"] == primary.PROVENANCE_SHA and
            receipt["phase326_localizer_sha256"] == primary.LEGACY_SHA and
            receipt["parent_localization_sha256"] == earlier.PARENT_SHA and
            receipt["parent_localizer_sha256"] == earlier.PARENT_SOURCE_SHA and
            receipt["map_files_sha256"] == evidence["original_map_sha256"] and
            receipt["database_sha256"] == evidence["db_sha256_after_mapping"] and
            receipt["dev_reads"] == 3 and receipt["cumulative_dev_reads"] == 18 and receipt["distinct_dev_images"] == 15 and
            receipt["final_reads"] == receipt["source_train_reads"] == 0 and receipt["final_roles_sealed"] == 41 and
            receipt["train_database_changed"] is False and receipt["thresholds"] == expected_thresholds and
            all(view["name"] == name and view["role"] == "dev" and len(view["sha256"]) == 64
                for name, view in (accepted | rejected).items()), "Frozen Phase 391B receipt differs")
    return receipt


def query_cells(keypoints):
    cells = np.clip(np.floor(4 * keypoints[:, :2] / np.array(primary.SIZE)).astype(int), 0, 3)
    return cells[:, 1] * 4 + cells[:, 0]


def accumulate_votes(train_db, descriptors, neighbors, cells, policy):
    votes = defaultdict(dict)
    if policy.get("cell_mutual"):
        bins = [np.flatnonzero(cells == cell) for cell in range(16)]
    else:
        bins = [np.arange(len(descriptors))]
    squared_ratio = legacy.LOWE_RATIO_SQUARED if policy["lowe_ratio"] == .80 else .49
    with patch.object(legacy, "LOWE_RATIO_SQUARED", squared_ratio):
        for image in neighbors:
            source, landmarks = legacy.triangulated(train_db, image)
            for rows in bins:
                for query, reference, distance in legacy.descriptor_candidates(descriptors[rows], source):
                    pair = int(rows[query]), int(landmarks[reference])
                    require(image.name not in votes[pair], "Duplicate landmark vote from one training view")
                    votes[pair][image.name] = distance
    return votes


def rank_key(votes, pair):
    return -len(votes[pair]), min(votes[pair].values()), *pair


def select_pairs(votes, cells, policy):
    minimum = policy["minimum_votes"]
    queries, landmarks, chosen = set(), set(), []
    if "winner_margin" in policy:
        by_query = defaultdict(list)
        for pair in votes:
            by_query[pair[0]].append(pair)
        eligible = []
        for pairs in by_query.values():
            ordered = sorted(pairs, key=lambda pair: rank_key(votes, pair))
            first = ordered[0]
            runner_up = len(votes[ordered[1]]) if len(ordered) > 1 else 0
            if len(votes[first]) >= minimum and len(votes[first]) - runner_up >= policy["winner_margin"]:
                eligible.append(first)
        for query, point in sorted(eligible, key=lambda pair: rank_key(votes, pair)):
            if point not in landmarks:
                landmarks.add(point)
                chosen.append((query, point))
    else:
        bins = [[] for _ in range(16)]
        for pair in sorted((pair for pair in votes if len(votes[pair]) >= minimum), key=lambda p: rank_key(votes, p)):
            bins[cells[pair[0]]].append(pair)
        cursors = [0] * len(bins)
        for _ in range(policy["cell_cap"]):
            for cell, candidates in enumerate(bins):
                while cursors[cell] < len(candidates):
                    query, point = candidates[cursors[cell]]
                    cursors[cell] += 1
                    if query not in queries and point not in landmarks:
                        queries.add(query)
                        landmarks.add(point)
                        chosen.append((query, point))
                        break
    return chosen


def evaluate(camera, xy, xyz):
    estimator = primary.pycolmap.estimate_and_refine_absolute_pose
    raw = {}

    def record(*args, **kwargs):
        result = estimator(*args, **kwargs)
        if result is not None:
            raw["mask"] = np.asarray(result["inlier_mask"], dtype=bool)
            raw["pose"] = np.asarray(result["cam_from_world"].matrix(), dtype=np.float64)
        return result

    with patch.object(primary.pycolmap, "estimate_and_refine_absolute_pose", record):
        pose, quality = legacy.localize(camera, xy, xyz)
    return pose, quality, raw


def record_attempt(directory, rank, index, policy, pairs, votes, cells, xy, xyz, intrinsics, quality, raw, accepted):
    path = directory / f"rank-{rank}-method-{index}.npz"
    mask = raw.get("mask", np.empty(0, dtype=bool))
    estimate = raw.get("pose", np.empty((0, 4), dtype=np.float64))
    before = np.bincount([cells[q] for q, _ in pairs], minlength=16).tolist()
    if raw:
        coordinates = xyz[mask] @ estimate[:, :3].T + estimate[:, 3]
        depths = coordinates[:, 2]
        errors = np.full(len(depths), np.inf)
        valid = np.isfinite(coordinates).all(axis=1) & (depths != 0)
        projected = coordinates[valid, :2] / depths[valid, None] * intrinsics[:2] + intrinsics[2:]
        errors[valid] = np.linalg.norm(xy[mask][valid] - projected, axis=1)
    else:
        depths, errors = np.empty(0), np.empty(0)
    with path.open("xb") as stream:
        np.savez(stream, query_indices=np.asarray([q for q, _ in pairs], dtype=np.int64),
                 landmark_ids=np.asarray([point for _, point in pairs], dtype=np.uint64),
                 distinct_votes=np.asarray([len(votes[pair]) for pair in pairs], dtype=np.int64),
                 xy=xy, xyz=xyz, camera_intrinsics=intrinsics, inlier_mask=mask,
                 estimated_world_to_camera=estimate, inlier_depths=depths, inlier_error_px=errors)
    return dict(**policy, neighbor_count=NEIGHBORS, accepted=accepted, quality=quality,
                pre_pnp_match_count=len(pairs), pre_pnp_query_cells=before, raw_estimate_available=bool(raw),
                evidence_file=path.name, evidence_sha256=digest(path))


def locate(database, reconstruction, camera, keypoints, descriptors, nearest, by_name, inherited, rank, evidence):
    cells = query_cells(keypoints)
    attempts = []
    for index, policy in enumerate(METHODS[rank], start=1):
        votes = accumulate_votes(database, descriptors, [by_name[name] for name in nearest], cells, policy)
        pairs = select_pairs(votes, cells, policy)
        xy = np.array([keypoints[query, :2] for query, _ in pairs], dtype=np.float64).reshape(-1, 2)
        xyz = np.array([reconstruction.points3D[point].xyz for _, point in pairs]).reshape(-1, 3)
        pose, quality, raw = evaluate(camera, xy, xyz)
        require(quality["matches"] == len(pairs), "Legacy pose evaluator changed the pre-PnP denominator")
        attempts.append(record_attempt(evidence, rank, index, policy, pairs, votes, cells, xy, xyz, camera.params,
                                       quality, raw, pose is not None))
        result = dict(inherited, intrinsics=camera.params.tolist(), quality=quality, neighbors=nearest)
        if pose is not None:
            quaternion = np.asarray(pose.rotation.quat)
            if quaternion[3] < 0:
                quaternion = -quaternion
            result.update(qvec=quaternion[[3, 0, 1, 2]].tolist(), tvec=np.asarray(pose.translation).tolist())
            return result, attempts, True
    return result, attempts, False


def build(work, images, manifest, wheel, parent_path, evidence):
    require(primary.pycolmap.__version__ == "3.13.0" and digest(wheel) == legacy.WHEEL_SHA,
            "Expected original pinned CPU PyCOLMAP wheel")
    binary = Path(primary.pycolmap._core.__file__)
    with ZipFile(wheel) as archive:
        require(sha256(archive.read("pycolmap/" + binary.name)).hexdigest() == digest(binary),
                "Imported PyCOLMAP extension differs from the original pinned wheel")
    model, frozen, roles, positions, registered, _, provenance = primary.frozen_inputs(work, manifest)
    parent = authenticate_parent(parent_path, roles, positions, provenance)
    names = sorted(parent["rejected"])
    reconstruction = primary.pycolmap.Reconstruction(str(model))
    by_name = {image.name: image for image in reconstruction.images.values()}
    database = work / "training.db"
    poses, rejected, attempts = dict(parent["poses"]), {}, {}
    try:
        with closing(legacy.open_db(database)) as train_db, TemporaryDirectory(prefix="phase391c-room-dev-") as temporary:
            camera, audit = primary.audit_geometry(reconstruction, train_db, roles["train"], registered, provenance["count_contract"])
            require(audit == parent["map_audit"], "Original and targeted training-map audits differ")
            scratch = Path(temporary)
            stage, dev_database = scratch / "dev", scratch / "dev.db"
            stage.mkdir()
            evidence.mkdir(mode=0o700)
            hashes = primary.stage_development(images, stage, names)
            require(hashes == {name: parent["rejected"][name]["sha256"] for name in names}, "Restaged rejected RGB source differs")
            legacy.extract_dev(stage, dev_database, names, camera)
            with closing(legacy.open_db(dev_database)) as dev_db:
                entries = legacy.database_records(dev_db)
                require(sorted(entries) == names, "Targeted CPU extraction left its two-view cohort")
                for name in names:
                    image_id, camera_id = entries[name]
                    size = dev_db.execute("select width, height from cameras where camera_id=?", (camera_id,)).fetchone()
                    require(size == primary.SIZE, "Development image differs from original raster size")
                    keypoints = legacy.table_array(dev_db, "keypoints", image_id, "<f4", {2, 4, 6})
                    descriptors = legacy.table_array(dev_db, "descriptors", image_id, np.uint8, {128})
                    require(len(keypoints) == len(descriptors), "Development keypoint and descriptor rows differ")
                    nearest = sorted(registered, key=lambda item: (abs(positions[item] - positions[name]), item))[:NEIGHBORS]
                    require(len(nearest) == len(set(nearest)) == NEIGHBORS and nearest == parent["rejected"][name]["neighbors"],
                            "Targeted policy changed the parent support set")
                    row, attempts[name], accepted = locate(train_db, reconstruction, camera, keypoints, descriptors,
                                                           nearest, by_name, parent["rejected"][name], positions[name], evidence)
                    (poses if accepted else rejected)[name] = row
    finally:
        for path, expected in frozen.items():
            primary.identify(path, expected)
        primary.identify(parent_path, PARENT_SHA)
        wal = database.with_name(database.name + "-wal")
        require(not wal.exists() or wal.stat().st_size == 0, "Frozen database gained WAL bytes")
    require(sorted(poses.keys() | rejected.keys()) == roles["dev"] and not poses.keys() & rejected.keys() and
            all(poses[name] == row for name, row in parent["poses"].items()), "Missing or changed carried pose")
    inherited = {key: value for key, value in parent.items() if key not in {
        "poses", "rejected", "status", "attempt", "dev_reads", "cumulative_dev_reads", "carried_accepted_poses",
        "fresh_gate_rows", "parent_localization_sha256", "parent_localizer_sha256", "fallback_attempts", "fallback_schedule",
    }}
    return dict(**inherited, status="PASS" if not rejected else "FAIL", attempt="targeted_matching",
                poses=poses, rejected=rejected, targeted_attempts=attempts, targeted_schedule=METHODS,
                parent_localization_sha256=PARENT_SHA, parent_localizer_sha256=PARENT_SOURCE_SHA,
                carried_accepted_poses=len(parent["poses"]), fresh_gate_rows=len(names), dev_reads=len(names),
                cumulative_dev_reads=parent["cumulative_dev_reads"] + len(names))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("work", "images", "manifest", "wheel", "parent", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    evidence = args.out.with_name(args.out.stem + "_artifacts")
    require(not os.path.lexists(args.out) and not os.path.lexists(evidence), "Use fresh Phase 391C result and evidence paths")
    result = build(args.work, args.images, args.manifest, args.wheel, args.parent, evidence)
    with args.out.open("x") as stream:
        json.dump(result, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
    return int(result["status"] != "PASS")


if __name__ == "__main__":
    raise SystemExit(main())
