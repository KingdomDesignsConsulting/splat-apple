"""Apply a frozen ranked fallback to the three rejected Room development views."""

import argparse
from contextlib import closing
from hashlib import sha256
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import localize_phase391_room_dev as original

legacy, require, digest, np = original.legacy, original.require, original.digest, original.np
PARENT_SHA = "5d56d57292685daedb2ac932b93f8570f8dded8299affa9d3ab8b63106c67973"
PARENT_SOURCE_SHA = "75d0cb78f951e510281a73f187f80ea10c9b1d98841007ef06e0e24cfc1aa98e"
ATTEMPTS = ((48, 1), (72, 1), (72, 2))


def authenticate_parent(path, roles, evidence):
    original.identify(Path(original.__file__), PARENT_SOURCE_SHA)
    original.identify(path, PARENT_SHA)
    receipt = original.read(path)
    poses, rejected = receipt["poses"], receipt["rejected"]
    require(receipt["phase"] == 391 and receipt["status"] == "FAIL" and len(poses) == 12 and len(rejected) == 3 and
            sorted(poses.keys() | rejected.keys()) == roles["dev"] and not poses.keys() & rejected.keys() and
            receipt["phase325_manifest_sha256"] == legacy.SPLIT_SHA and
            receipt["phase326_map_evidence_sha256"] == original.MAP_EVIDENCE_SHA and
            receipt["phase358_provenance_sha256"] == original.PROVENANCE_SHA and
            receipt["phase326_localizer_sha256"] == original.LEGACY_SHA and
            receipt["map_files_sha256"] == evidence["original_map_sha256"] and
            receipt["database_sha256"] == evidence["db_sha256_after_mapping"] and
            receipt["dev_reads"] == 15 and receipt["final_reads"] == receipt["source_train_reads"] == 0 and
            receipt["final_roles_sealed"] == 41 and receipt["train_database_changed"] is False and
            all(view["name"] == name and view["role"] == "dev" and len(view["sha256"]) == 64 and
                len(view["neighbors"]) == legacy.NEIGHBORS for name, view in (poses | rejected).items()),
            "Original Phase 391 cohort, frozen inputs or receipt differs")
    thresholds = dict(temporal_neighbors=legacy.NEIGHBORS, lowe_ratio_squared=legacy.LOWE_RATIO_SQUARED,
                      max_error_px=legacy.MAX_ERROR, min_inliers=legacy.MIN_INLIERS,
                      min_inlier_ratio=legacy.MIN_INLIER_RATIO, min_cells=legacy.MIN_CELLS,
                      min_axis_span=legacy.MIN_AXIS_SPAN, ransac_seed=legacy.SEED)
    require(receipt["thresholds"] == thresholds, "Original Phase 391 numerical thresholds differ")
    return receipt


def add_votes(train_db, query, neighbors, votes):
    for image in neighbors:
        descriptors, points = legacy.triangulated(train_db, image)
        for query_index, reference_index, distance in legacy.descriptor_candidates(query, descriptors):
            by_name = votes.setdefault((query_index, int(points[reference_index])), {})
            require(image.name not in by_name, "Repeated neighbor vote for one query and landmark")
            by_name[image.name] = distance


def unique_matches(votes, minimum):
    ranking = sorted((key for key, neighbors in votes.items() if len(neighbors) >= minimum),
                     key=lambda key: (-len(votes[key]), min(votes[key].values()), *key))
    matches, queries, points = [], set(), set()
    for query, landmark in ranking:
        if query not in queries and landmark not in points:
            queries.add(query)
            points.add(landmark)
            matches.append((query, landmark))
    return matches


def locate(database, reconstruction, camera, keypoints, descriptors, nearest, by_name, inherited):
    votes, attempts = {}, []
    already_matched = 0
    for width, minimum in ATTEMPTS:
        add_votes(database, descriptors, [by_name[name] for name in nearest[already_matched:width]], votes)
        already_matched = width
        pairs = unique_matches(votes, minimum)
        xy = np.array([keypoints[query, :2] for query, _ in pairs], dtype=np.float64).reshape(-1, 2)
        xyz = np.array([reconstruction.points3D[point].xyz for _, point in pairs]).reshape(-1, 3)
        pose, quality = legacy.localize(camera, xy, xyz)
        attempts.append(dict(neighbor_count=width, minimum_distinct_neighbor_votes=minimum,
                             accepted=pose is not None, quality=quality))
        result = dict(inherited, intrinsics=camera.params.tolist(), quality=quality, neighbors=nearest[:width])
        if pose is not None:
            quaternion = np.asarray(pose.rotation.quat)
            if quaternion[3] < 0:
                quaternion = -quaternion
            result.update(qvec=quaternion[[3, 0, 1, 2]].tolist(), tvec=np.asarray(pose.translation).tolist())
            return result, attempts, True
    return result, attempts, False


def build(work, images, manifest, wheel, parent_path):
    require(original.pycolmap.__version__ == "3.13.0" and digest(wheel) == legacy.WHEEL_SHA,
            "Expected the original pinned CPU PyCOLMAP wheel")
    binary = Path(original.pycolmap._core.__file__)
    with ZipFile(wheel) as archive:
        require(sha256(archive.read("pycolmap/" + binary.name)).hexdigest() == digest(binary),
                "Imported PyCOLMAP extension differs from the original pinned wheel")
    model, frozen, roles, positions, registered, _, evidence = original.frozen_inputs(work, manifest)
    parent = authenticate_parent(parent_path, roles, evidence)
    names = sorted(parent["rejected"])
    reconstruction = original.pycolmap.Reconstruction(str(model))
    by_name = {image.name: image for image in reconstruction.images.values()}
    database = work / "training.db"
    poses, rejected, attempts = dict(parent["poses"]), {}, {}
    try:
        with closing(legacy.open_db(database)) as train_db, TemporaryDirectory(prefix="phase391b-room-dev-") as temporary:
            camera, audit = original.audit_geometry(reconstruction, train_db, roles["train"], registered,
                                                    evidence["count_contract"])
            require(audit == parent["map_audit"], "Original and fallback training-map audits differ")
            scratch = Path(temporary)
            stage, dev_database = scratch / "dev", scratch / "dev.db"
            stage.mkdir()
            source_hashes = original.stage_development(images, stage, names)
            require(source_hashes == {name: parent["rejected"][name]["sha256"] for name in names},
                    "Restaged rejected development pixels differ from the original run")
            legacy.extract_dev(stage, dev_database, names, camera)
            with closing(legacy.open_db(dev_database)) as dev_db:
                entries = legacy.database_records(dev_db)
                require(sorted(entries) == names, "CPU fallback feature extraction left its three-view cohort")
                for name in names:
                    image_id, camera_id = entries[name]
                    dimensions = dev_db.execute("select width, height from cameras where camera_id=?", (camera_id,)).fetchone()
                    require(dimensions == original.SIZE, "Development image differs from original raster size")
                    keypoints = legacy.table_array(dev_db, "keypoints", image_id, "<f4", {2, 4, 6})
                    descriptors = legacy.table_array(dev_db, "descriptors", image_id, np.uint8, {128})
                    require(len(keypoints) == len(descriptors), "Development keypoints and descriptor rows differ")
                    nearest = sorted(registered, key=lambda item: (abs(positions[item] - positions[name]), item))[:ATTEMPTS[-1][0]]
                    require(len(nearest) == len(set(nearest)) == ATTEMPTS[-1][0], "Missing registered fallback neighbors")
                    row, attempts[name], accepted = locate(train_db, reconstruction, camera, keypoints, descriptors,
                                                           nearest, by_name, parent["rejected"][name])
                    (poses if accepted else rejected)[name] = row
    finally:
        for path, expected in frozen.items():
            original.identify(path, expected)
        original.identify(parent_path, PARENT_SHA)
        wal = database.with_name(database.name + "-wal")
        require(not wal.exists() or wal.stat().st_size == 0, "Frozen database gained WAL bytes")

    require(sorted(poses.keys() | rejected.keys()) == roles["dev"] and not poses.keys() & rejected.keys() and
            all(poses[name] == row for name, row in parent["poses"].items()), "Composite lost or changed a carried pose")
    inherited = {key: value for key, value in parent.items() if key not in {"poses", "rejected", "dev_reads", "status"}}
    return dict(**inherited, status="PASS" if not rejected else "FAIL", attempt="ranked_fallback",
                poses=poses, rejected=rejected, fallback_attempts=attempts,
                fallback_schedule=[dict(neighbor_count=width, minimum_distinct_neighbor_votes=minimum)
                                   for width, minimum in ATTEMPTS],
                parent_localization_sha256=PARENT_SHA, parent_localizer_sha256=PARENT_SOURCE_SHA,
                carried_accepted_poses=len(parent["poses"]), fresh_gate_rows=len(names),
                dev_reads=len(names), cumulative_dev_reads=parent["dev_reads"] + len(names),
                distinct_dev_images=len(roles["dev"]),
                cpu_thread_request=dict(sift_num_threads=3, legacy_import_environment={
                    key: os.environ.get(key) for key in ("OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS")
                }))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("work", "images", "manifest", "wheel", "parent", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    require(not os.path.lexists(args.out), "Use a fresh Phase 391 fallback result path")
    result = build(args.work, args.images, args.manifest, args.wheel, args.parent)
    with args.out.open("x") as stream:
        json.dump(result, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
    return int(result["status"] != "PASS")


if __name__ == "__main__":
    raise SystemExit(main())
