"""Localize the frozen Room dev views against its 251 registered training cameras."""

import argparse
from collections import Counter
from contextlib import closing
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import stat
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import localize_phase326_room_dev as legacy

np = legacy.np
pycolmap = legacy.pycolmap
require, digest, read = legacy.require, legacy.digest, legacy.read
DOC = Path(__file__).resolve().parent
LEGACY_SHA = "f1fa35923d88398b61459102f6eb4d7217837fd2e491672e989739dbb5a6d8f9"
MAP_EVIDENCE = "phase326_first_map_independent_readback.json"
MAP_EVIDENCE_SHA = "410abecf070bbd1516e9ea970cf29b181fd13b67e386dcc6c7c9af3c1dc15fd1"
PROVENANCE = "phase358_room_provenance_independent.json"
PROVENANCE_SHA = "d462eb84e4abb016131018cebe0b952d4e1883c5d6956666f7e53a52b9d003f7"
STAGED_SHA = "72318c15909fc5566ab98ef8f731f6652456cdb87b5351d7d918d01070395d1c"
PROTOCOL_SHA = "57ebddeca3cc506daa172045ffcba999f5fe0d2558c2526773e7976fc4b9bf6f"
ROLE_COUNTS = {"train": 255, "dev": 15, "final": 41}
SIZE = (1557, 1038)
MAX_IMAGE_BYTES = 16 * 2**20


def identify(path, expected):
    require(path.is_file() and not path.is_symlink() and digest(path) == expected,
            f"Frozen Room provenance differs for {path.name}")


def frozen_inputs(work, manifest):
    identify(Path(legacy.__file__), LEGACY_SHA)
    identify(manifest, legacy.SPLIT_SHA)
    identify(DOC / MAP_EVIDENCE, MAP_EVIDENCE_SHA)
    identify(DOC / PROVENANCE, PROVENANCE_SHA)
    metadata = read(manifest)
    evidence = read(DOC / MAP_EVIDENCE)
    prior = read(DOC / PROVENANCE)
    frozen = {work / "protocol.json": PROTOCOL_SHA, work / "staged.json": STAGED_SHA,
              work / "failure.json": evidence["original_failure_sha256"],
              work / "training.db": evidence["db_sha256_after_mapping"]}
    model = work / "sparse" / "0"
    map_digests = evidence["original_map_sha256"]
    require({path.name for path in model.glob("*.bin")} == set(map_digests), "Frozen sparse model members differ")
    frozen.update({model / name: value for name, value in map_digests.items()})
    for path, expected in frozen.items():
        identify(path, expected)
    roles = {role: sorted(row["name"] for row in metadata["views"] if row["role"] == role) for role in ROLE_COUNTS}
    positions = {row["name"]: i for i, row in enumerate(metadata["views"])}
    omitted = sorted(row["name"] for row in evidence["missing_training_views"])
    protocol = read(work / "protocol.json")
    staged = read(work / "staged.json")["training_views"]
    require(Counter(row["role"] for row in metadata["views"]) == ROLE_COUNTS == metadata["role_counts"] and
            len(positions) == sum(ROLE_COUNTS.values()) and all(Path(name).name == name for name in positions) and
            [row["name"] for row in staged] == roles["train"] and set(omitted) <= set(roles["train"]) and len(omitted) == 4 and
            metadata["scene"] == "Mip-NeRF 360 Room" and metadata["image_variant"] == "images_2" and
            evidence["status"] == "INCOMPLETE" and evidence["count_contract"]["selected_registered"] == 251 and
            evidence["phase325_manifest_sha256"] == protocol["phase325_manifest_sha256"] == legacy.SPLIT_SHA and
            protocol["source_map_reads"] == 0 and protocol["source_pose_seed"] is False and
            read(work / "failure.json")["stage"] == "map validation" and
            prior["status"] == "VERIFIED" and prior["original_quality_gate"] == "INCOMPLETE_251_OF_255" and
            (prior["independently_verified_training_frames"], prior["untouched_development_roles"],
             prior["untouched_final_roles"]) == (251, 15, 41), "Room map, failed gate or frozen roles differ")
    registered = sorted(set(roles["train"]) - set(omitted))
    return model, frozen, roles, positions, registered, omitted, evidence


def audit_geometry(reconstruction, database, train_names, registered, counts):
    entries = legacy.database_records(database)
    all_ids = {image_id for image_id, _ in entries.values()}
    require(sorted(entries) == train_names and len(all_ids) == len(entries) == counts["train_only_database"] == 255,
            "Frozen SQLite contains a nontraining, duplicate or missing image")
    images = {img.image_id: img for img in reconstruction.images.values()}
    require(sorted(img.name for img in images.values()) == registered and len(images) == 251 and
            all(img.has_pose and entries[img.name] == (img.image_id, img.camera_id) for img in images.values()),
            "Registered image IDs do not match the frozen training cohort")
    require(len(reconstruction.cameras) == 1, "Expected one original trained camera")
    camera = next(iter(reconstruction.cameras.values()))
    require(camera.model.name == "PINHOLE" and (camera.width, camera.height) == SIZE and
            len(camera.params) == 4 and np.isfinite(camera.params).all() and min(camera.params[:2]) > 0 and
            all(img.camera_id == camera.camera_id for img in images.values()), "Original calibration differs")
    pair_sizes = {}
    for table in ("matches", "two_view_geometries"):
        pairs = list(database.execute(f"select pair_id, rows from {table}"))
        require(all(0 < a < b and a in all_ids and b in all_ids and rows >= 0
                    for (a, b), rows in ((divmod(key, 2147483647), rows) for key, rows in pairs)),
                "Matched pair refers outside the 255 training database images")
        pair_sizes[table] = dict(rows=len(pairs), nonempty=sum(rows > 0 for _, rows in pairs))
    require(pair_sizes == counts["training_pair_tables"], "Frozen training pair-table count differs")
    feature_rows = {table: dict(database.execute(f"select image_id, rows from {table}"))
                    for table in ("keypoints", "descriptors")}
    require(feature_rows["keypoints"] == feature_rows["descriptors"] and set(feature_rows["keypoints"]) == all_ids and
            sum(feature_rows["keypoints"].values()) == counts["training_feature_rows"], "Training feature inventory differs")

    observed = {}
    for image_id, image in images.items():
        points = list(image.points2D)
        require(len(points) == feature_rows["keypoints"][image_id], "Registered descriptor indices differ from map")
        observed.update({(image_id, index): pt.point3D_id for index, pt in enumerate(points) if pt.has_point3D()})
    total = len(observed)
    cameras_per_track = 0
    for point_id, point in reconstruction.points3D.items():
        require(np.isfinite(point.xyz).all() and math.isfinite(point.error), "Nonfinite map landmark")
        distinct = set()
        for item in point.track.elements:
            require(observed.pop((item.image_id, item.point2D_idx), None) == point_id,
                    "Landmark backlink is invalid, duplicated or unregistered")
            distinct.add(item.image_id)
        require(len(distinct) >= 2, "Landmark lacks two registered training cameras")
        cameras_per_track += len(distinct)
    require(not observed and len(reconstruction.points3D) == 44676 and total >= cameras_per_track > 0,
            "Fixed registered training map failed track readback")
    return camera, dict(database_training_images=len(entries), registered_training_images=len(images),
                        points=len(reconstruction.points3D), tracked_observations=total,
                        distinct_camera_track_entries=cameras_per_track, pair_tables=pair_sizes,
                        database_feature_rows=sum(feature_rows["keypoints"].values()))


def stage_development(images, stage, names):
    literals = {}
    root = images.resolve(strict=True)
    require(root.is_dir(), "Room development image directory is missing")
    for name in names:
        require(Path(name).name == name, "Invalid frozen development filename")
        descriptor = os.open(root / name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        with os.fdopen(descriptor, "rb") as stream:
            info = os.fstat(stream.fileno())
            require(stat.S_ISREG(info.st_mode) and 0 < info.st_size <= MAX_IMAGE_BYTES, "Invalid development photo")
            content = stream.read(info.st_size + 1)
            require(len(content) == info.st_size, "Development photo length changed")
        literals[name] = sha256(content).hexdigest()
        with (stage / name).open("xb") as output:
            output.write(content)
    return literals


def build(work, images, manifest, wheel):
    require(pycolmap.__version__ == "3.13.0" and digest(wheel) == legacy.WHEEL_SHA,
            "Expected the original pinned CPU PyCOLMAP wheel")
    binary = Path(pycolmap._core.__file__)
    with ZipFile(wheel) as archive:
        require(sha256(archive.read("pycolmap/" + binary.name)).hexdigest() == digest(binary),
                "Imported PyCOLMAP extension differs from the original pinned wheel")
    model, frozen, roles, positions, registered, omitted, evidence = frozen_inputs(work, manifest)
    database = work / "training.db"
    reconstruction = pycolmap.Reconstruction(str(model))
    by_name = {image.name: image for image in reconstruction.images.values()}
    poses, rejected = {}, {}
    try:
        with closing(legacy.open_db(database)) as train_db, TemporaryDirectory(prefix="phase391-room-dev-") as temporary:
            camera, audit = audit_geometry(reconstruction, train_db, roles["train"], registered, evidence["count_contract"])
            scratch = Path(temporary)
            stage, dev_database = scratch / "dev", scratch / "dev.db"
            stage.mkdir()
            source_hashes = stage_development(images, stage, roles["dev"])
            legacy.extract_dev(stage, dev_database, roles["dev"], camera)
            with closing(legacy.open_db(dev_database)) as dev_db:
                entries = legacy.database_records(dev_db)
                require(sorted(entries) == roles["dev"], "CPU feature extraction left its 15-view development cohort")
                for name in roles["dev"]:
                    image_id, camera_id = entries[name]
                    dimensions = dev_db.execute("select width, height from cameras where camera_id=?", (camera_id,)).fetchone()
                    require(dimensions == SIZE, "Development image differs from original trained raster size")
                    keypoints = legacy.table_array(dev_db, "keypoints", image_id, "<f4", {2, 4, 6})
                    descriptors = legacy.table_array(dev_db, "descriptors", image_id, np.uint8, {128})
                    require(len(keypoints) == len(descriptors), "Development keypoints and descriptor rows differ")
                    neighbors = sorted(registered, key=lambda item: (abs(positions[item] - positions[name]), item))[:legacy.NEIGHBORS]
                    pairs = legacy.assemble(train_db, descriptors, [by_name[item] for item in neighbors])
                    xy = np.array([keypoints[query, :2] for query, _ in pairs], dtype=np.float64).reshape(-1, 2)
                    xyz = np.array([reconstruction.points3D[point].xyz for _, point in pairs]).reshape(-1, 3)
                    pose, quality = legacy.localize(camera, xy, xyz)
                    row = dict(name=name, role="dev", sha256=source_hashes[name], image_size=list(SIZE),
                               model="PINHOLE", intrinsics=camera.params.tolist(), quality=quality, neighbors=neighbors)
                    if pose is None:
                        rejected[name] = row
                    else:
                        quaternion = np.asarray(pose.rotation.quat)
                        if quaternion[3] < 0:
                            quaternion = -quaternion
                        poses[name] = dict(row, qvec=quaternion[[3, 0, 1, 2]].tolist(),
                                           tvec=np.asarray(pose.translation).tolist())
    finally:
        for path, expected in frozen.items():
            identify(path, expected)
        initial_wal = database.with_name(database.name + "-wal")
        require(not initial_wal.exists() or initial_wal.stat().st_size == 0, "Frozen database gained WAL bytes")

    require(sorted(poses.keys() | rejected.keys()) == roles["dev"] and not poses.keys() & rejected.keys(),
            "Missing or duplicated frozen development outcome")
    return dict(phase=391, status="PASS" if not rejected else "FAIL", poses=poses, rejected=rejected,
                scope="Development interpolation using the fixed 251-view training-only map",
                original_full_map_gate="INCOMPLETE_251_OF_255", omitted_unregistered_training=omitted,
                phase325_manifest_sha256=legacy.SPLIT_SHA, phase326_map_evidence_sha256=MAP_EVIDENCE_SHA,
                phase358_provenance_sha256=PROVENANCE_SHA, phase326_localizer_sha256=LEGACY_SHA,
                map_files_sha256=evidence["original_map_sha256"], database_sha256=evidence["db_sha256_after_mapping"],
                map_audit=audit, camera_coordinate_convention="COLMAP pixel corners; W2C qvec wxyz",
                pycolmap=pycolmap.__version__, numpy=np.__version__, pycolmap_wheel_sha256=legacy.WHEEL_SHA,
                dev_reads=len(roles["dev"]), final_reads=0, final_roles_sealed=len(roles["final"]), source_train_reads=0,
                legacy_pose_or_calibration_seed=False, calibration_refined=False, train_database_changed=False,
                thresholds=dict(temporal_neighbors=legacy.NEIGHBORS, lowe_ratio_squared=legacy.LOWE_RATIO_SQUARED,
                                max_error_px=legacy.MAX_ERROR, min_inliers=legacy.MIN_INLIERS,
                                min_inlier_ratio=legacy.MIN_INLIER_RATIO, min_cells=legacy.MIN_CELLS,
                                min_axis_span=legacy.MIN_AXIS_SPAN, ransac_seed=legacy.SEED))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("work", "images", "manifest", "wheel", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    require(not os.path.lexists(args.out), "Use a fresh Phase 391 result path")
    result = build(args.work, args.images, args.manifest, args.wheel)
    with args.out.open("x") as stream:
        json.dump(result, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
    return int(result["status"] != "PASS")


if __name__ == "__main__":
    raise SystemExit(main())
