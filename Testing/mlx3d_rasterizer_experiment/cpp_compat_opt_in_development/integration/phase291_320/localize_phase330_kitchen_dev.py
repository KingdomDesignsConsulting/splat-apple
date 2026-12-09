"""Localize the frozen Kitchen development cohort against a reviewed train map."""

import argparse
from contextlib import closing
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import localize_phase326_room_dev as shared
from run_phase326_room_train_map import authenticate_pycolmap, stage_images
import run_phase329_kitchen_train_map as map_builder

SPLIT_SHA = map_builder.P328_MANIFEST_SHA256
DEV_COUNT = 12
P326_LOCALIZER_SHA = "f1fa35923d88398b61459102f6eb4d7217837fd2e491672e989739dbb5a6d8f9"
PHASE = 330


def frozen_inputs(root, manifest, map_receipt_sha256):
    shared.require(shared.digest(manifest) == SPLIT_SHA, "Kitchen split digest differs")
    metadata = shared.read(manifest)
    positions = {row["name"]: index for index, row in enumerate(metadata["views"])}
    train = map_builder.training_split(manifest)
    dev = [row["name"] for row in metadata["views"] if row["role"] == "dev"]
    final = [row["name"] for row in metadata["views"] if row["role"] == "final"]
    shared.require(len(train) == 255 and len(dev) == len(final) == DEV_COUNT
                   and len(set(train) | set(dev) | set(final)) == len(positions) == 279,
                   "Invalid frozen Kitchen camera roles")

    receipt_path = root / "receipt.json"
    shared.require(shared.digest(receipt_path) == map_receipt_sha256, "Map receipt lacks the reviewed identity")
    receipt = shared.read(receipt_path)
    shared.require(receipt["phase"] == map_builder.PHASE and receipt["status"] == "PASS"
                   and receipt["phase328_manifest_sha256"] == SPLIT_SHA
                   and receipt["registered_names"] == train
                   and [row["name"] for row in receipt["training_views"]] == train
                   and receipt["source_map_reads"] == 0 and receipt["source_pose_seed"] is False
                   and receipt["heldout_image_reads"] == 0 and receipt["fit_device"] == "CPU only"
                   and receipt["points"] >= 4096 and receipt["single_camera_tracks"] == 0,
                   "Kitchen map did not pass the frozen provenance gate")
    model, db, staged = root / "sparse" / "0", root / "training.db", root / "train_images"
    shared.require(all(path.is_dir() and not path.is_symlink() for path in (root, model.parent, model, staged))
                   and db.is_file() and not db.is_symlink(), "Unexpected frozen map layout")
    hashes = receipt["model_files_sha256"]
    shared.require({"cameras.bin", "images.bin", "points3D.bin"} <= set(hashes)
                   and set(hashes) == {item.name for item in model.iterdir()}
                   and all(Path(name).name == name and name.endswith(".bin") for name in hashes),
                   "Unexpected frozen map file inventory")
    shared.require({path.name for path in staged.iterdir()} == set(train)
                   and all((staged / row["name"]).is_file() and not (staged / row["name"]).is_symlink()
                           and shared.digest(staged / row["name"]) == row["sha256"]
                           for row in receipt["training_views"]),
                   "Training file identities differ")
    verify_digests(receipt_path, map_receipt_sha256, model, db, receipt)
    return positions, train, dev, receipt, model, db


def verify_digests(receipt_path, receipt_sha, model, db, receipt):
    shared.require(shared.digest(receipt_path) == receipt_sha
                   and shared.digest(db) == receipt["database_sha256"]
                   and all((model / name).is_file() and not (model / name).is_symlink()
                           and shared.digest(model / name) == expected
                           for name, expected in receipt["model_files_sha256"].items()),
                   "Frozen map or database identity differs")


def fit_view(dev_db, train_db, camera, by_name, point_map, name, entry, around, raw_sha):
    image_id, camera_id = entry
    size = dev_db.execute("select width, height from cameras where camera_id=?", (camera_id,)).fetchone()
    shared.require(size == (camera.width, camera.height), "Dev decode and trained calibration differ")
    keypoints = shared.table_array(dev_db, "keypoints", image_id, "<f4", {2, 4, 6})
    descriptors = shared.table_array(dev_db, "descriptors", image_id, shared.np.uint8, {128})
    shared.require(len(keypoints) == len(descriptors), "Dev feature dimensions differ")
    pairs = shared.assemble(train_db, descriptors, [by_name[neighbor] for neighbor in around])
    xy = shared.np.array([keypoints[index, :2] for index, _ in pairs], dtype=shared.np.float64).reshape(-1, 2)
    xyz = shared.np.array([point_map[point].xyz for _, point in pairs], dtype=shared.np.float64).reshape(-1, 3)
    pose, evidence = shared.localize(camera, xy, xyz)
    record = dict(name=name, role="dev", sha256=raw_sha, image_size=list(size),
                  model="PINHOLE", intrinsics=camera.params.tolist(), quality=evidence)
    if pose is None:
        return False, record
    wlast = shared.np.asarray(pose.rotation.quat)
    if wlast[3] < 0:
        wlast = -wlast
    return True, dict(**record, qvec=wlast[[3, 0, 1, 2]].tolist(), tvec=pose.translation.tolist())


def build(root, images, manifest, wheel, map_receipt_sha256):
    authenticate_pycolmap(wheel)
    shared.require(shared.pycolmap.__version__ == "3.13.0"
                   and shared.digest(Path(shared.__file__)) == P326_LOCALIZER_SHA,
                   "Frozen development localization engine differs")
    positions, train, dev, receipt, model, db = frozen_inputs(root, manifest, map_receipt_sha256)
    shared.require(images.name == "images_2" and images.parent.name == "kitchen"
                   and images.is_dir() and not images.is_symlink() and not images.parent.is_symlink(),
                   "Wrong authorized Kitchen image variant")
    with closing(shared.open_db(db)):
        graph = map_builder.audit_graph(db, train, (*map_builder.QUADRATIC_GAPS, *map_builder.EXTRA_GAPS))
    shared.require(graph == receipt["database_inventory"], "Kitchen pair inventory differs from the receipt")
    reconstruction = shared.pycolmap.Reconstruction(str(model))
    by_name = {image.name: image for image in reconstruction.images.values()}
    poses, rejected = {}, {}
    with closing(shared.open_db(db)) as train_db, TemporaryDirectory(prefix="phase330-kitchen-dev-") as working:
        camera, audit = shared.audit_geometry(reconstruction, train_db, train, receipt["camera"])
        shared.require(audit["pair_rows"] == {"matches": 2784, "two_view_geometries": 2784}
                       and audit["points"] == receipt["points"], "Kitchen map audit differs")
        work = Path(working)
        stage, dev_database = work / "dev", work / "dev.db"
        rows = stage_images(images, stage, dev)
        shared.extract_dev(stage, dev_database, dev, camera)
        with closing(shared.open_db(dev_database)) as dev_db:
            entries = shared.database_records(dev_db)
            shared.require(set(entries) == set(dev),
                           "Development extraction cohort differs")
            for row in rows:
                name = row["name"]
                around = sorted(train, key=lambda member: (abs(positions[member] - positions[name]), member))
                passed, record = fit_view(dev_db, train_db, camera, by_name, reconstruction.points3D,
                                          name, entries[name], around[:shared.NEIGHBORS], row["sha256"])
                (poses if passed else rejected)[name] = record
    verify_digests(root / "receipt.json", map_receipt_sha256, model, db, receipt)
    return dict(phase=PHASE, status="PASS" if len(poses) == DEV_COUNT and not rejected else "FAIL",
                phase328_manifest_sha256=SPLIT_SHA, map_phase=map_builder.PHASE,
                map_receipt_sha256=map_receipt_sha256, map_files_sha256=receipt["model_files_sha256"],
                database_sha256=receipt["database_sha256"], pycolmap=shared.pycolmap.__version__,
                numpy=shared.np.__version__, pycolmap_wheel_sha256=shared.WHEEL_SHA, map_audit=audit,
                reference_localizer_sha256=P326_LOCALIZER_SHA,
                camera_coordinate_convention="COLMAP pixel corners; W2C qvec wxyz",
                dev_reads=len(dev), final_reads=0, legacy_pose_or_calibration_seed=False,
                calibration_refined=False, train_database_changed=False,
                thresholds=dict(temporal_neighbors=shared.NEIGHBORS, lowe_ratio_squared=shared.LOWE_RATIO_SQUARED,
                                max_error_px=shared.MAX_ERROR, min_inliers=shared.MIN_INLIERS,
                                min_inlier_ratio=shared.MIN_INLIER_RATIO, min_cells=shared.MIN_CELLS,
                                min_axis_span=shared.MIN_AXIS_SPAN, ransac_seed=shared.SEED),
                poses=poses, rejected=rejected)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("work", "images", "manifest", "wheel", "out"):
        parser.add_argument("--" + option, type=Path, required=True)
    parser.add_argument("--map-receipt-sha256", required=True)
    args = parser.parse_args()
    shared.require(not args.out.exists(), "Output already exists")
    result = build(args.work, args.images, args.manifest, args.wheel, args.map_receipt_sha256)
    with args.out.open("x") as stream:
        json.dump(result, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
    return int(result["status"] != "PASS")


if __name__ == "__main__":
    raise SystemExit(main())
