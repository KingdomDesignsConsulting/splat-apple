"""Build and authenticate the fresh Phase 325 Room training-only map on CPU."""
import argparse
from collections import Counter
from hashlib import sha256
from importlib.util import find_spec
import json
import os
from pathlib import Path
from shutil import copyfile
import sqlite3
from time import perf_counter
from zipfile import ZipFile


PHASE = 326
MANIFEST_SHA256 = "adce91b1fb6ee72c700b60c729d5942db96ab9ceb0348292dbe07593f28f8952"
WHEEL_SHA256 = "6f1c0e6c7594caaa5fd3f556a01a349ddeb41f1c5b06579eeb51acb14395f606"
PYCOLMAP_VERSION = "3.13.0"
THREADS = 3
PAIR_FACTOR = 2_147_483_647
SEED = 17


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def digest(path):
    with path.open("rb") as stream:
        h = sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write_stage(path, **payload):
    # Keep the stage trail immutable, including failures and completed subsets.
    with path.open("x") as stream:
        json.dump(payload, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())


def split(manifest):
    blob = manifest.read_bytes()
    require(sha256(blob).hexdigest() == MANIFEST_SHA256, "Phase 325 manifest identity differs")
    data = json.loads(blob)
    entries = data["views"]
    names = [row["name"] for row in entries]
    require(data["phase"] == 325 and data["image_variant"] == "images_2"
            and Counter(row["role"] for row in entries) == {"train": 255, "dev": 15, "final": 41}
            and len(names) == len(set(names)) and names == sorted(names)
            and all(Path(name).name == name and name not in ("", ".", "..") for name in names),
            "Phase 325 partition differs")
    return [row["name"] for row in entries if row["role"] == "train"]


def stage_images(image_root, destination, names):
    destination.mkdir()
    records = []
    # Resolve only training filenames from the pinned phase manifest.
    for name in names:
        origin = image_root / name
        require(origin.is_file() and not origin.is_symlink(), "Missing regular training image")
        target = destination / name
        origin_digest = digest(origin)
        copyfile(origin, target)
        require(not target.is_symlink() and digest(target) == origin_digest, "Training copy differs")
        records.append(dict(name=name, sha256=origin_digest))
    require(sorted(path.name for path in destination.iterdir()) == names, "Forbidden staged image")
    return records


def database_inventory(path, names):
    with sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True) as db:
        rows = list(db.execute("SELECT image_id, name FROM images"))
        ids = {row[0] for row in rows}
        require(sorted(row[1] for row in rows) == names, "Database contains an unexpected image")
        features = {}
        for table in ("keypoints", "descriptors"):
            by_id = dict(db.execute(f"SELECT image_id, rows FROM {table}"))
            require(set(by_id) == ids and all(count > 0 for count in by_id.values()),
                    "Incomplete or forbidden feature table")
            features[table] = by_id
        require(features["keypoints"] == features["descriptors"], "Feature counts differ")
        counts = {}
        for table in ("matches", "two_view_geometries"):
            rows = list(db.execute(f"SELECT pair_id, rows FROM {table}"))
            for pair, _ in rows:
                image_a, image_b = divmod(pair, PAIR_FACTOR)
                require(image_a in ids and image_b in ids and image_a < image_b, "Forbidden match endpoint")
            counts[table] = dict(rows=len(rows), nonempty=sum(count > 0 for _, count in rows))
    require(counts["two_view_geometries"]["nonempty"] > 0, "No verified training-only matches")
    return dict(images=len(ids), feature_rows=sum(features["keypoints"].values()), pairs=counts)


def model_inventory(np, reconstruction, names):
    registered = sorted(reconstruction.reg_image_ids(), key=lambda i: reconstruction.image(i).name)
    images = {image_id: reconstruction.image(image_id) for image_id in registered}
    registered_names = [image.name for image in images.values()]
    require(set(registered_names) <= set(names)
            and len(registered_names) == len(set(registered_names))
            and all(image.name in names for image in reconstruction.images.values()),
            "Map contains a forbidden image")
    cameras = list(reconstruction.cameras.values())
    require(len(cameras) == 1 and cameras[0].model.name == "PINHOLE", "Unsupported mapped camera")
    camera = cameras[0]
    require(len(camera.params) == 4 and np.isfinite(camera.params).all() and min(camera.params[:2]) > 0
            and all(image.camera_id == camera.camera_id for image in images.values()),
            "Invalid train-only intrinsic calibration")
    poses = []
    for image in images.values():
        cam_from_world = image.cam_from_world()
        q, t = cam_from_world.rotation.quat, cam_from_world.translation
        require(np.isfinite(q).all() and abs(np.linalg.norm(q) - 1) <= 1e-8 and np.isfinite(t).all(),
                "Invalid registered training pose")
        poses.append(dict(name=image.name, qvec=q[[3, 0, 1, 2]].tolist(), tvec=t.tolist()))

    observations, single_camera_tracks = 0, 0
    for point_id, point in reconstruction.points3D.items():
        require(np.isfinite(point.xyz).all() and np.isfinite(point.error), "Nonfinite reconstructed point")
        seen = set()
        for entry in point.track.elements:
            image_id, index = entry.image_id, entry.point2D_idx
            require(image_id in images and 0 <= index < images[image_id].num_points2D()
                    and images[image_id].point2D(index).point3D_id == point_id,
                    "Track enters forbidden image or fails its mapped backlink")
            seen.add(image_id)
            observations += 1
        single_camera_tracks += len(seen) < 2
    return dict(
        camera=dict(id=camera.camera_id, model="PINHOLE", size=[camera.width, camera.height],
                    params=camera.params.tolist()),
        registered_names=registered_names,
        missing_training_names=sorted(set(names) - set(registered_names)),
        training_poses=poses,
        points=reconstruction.num_points3D(),
        observations=observations,
        single_camera_tracks=single_camera_tracks,
    )


def authenticate_pycolmap(wheel):
    require(digest(wheel) == WHEEL_SHA256, "Local pinned CPU PyCOLMAP wheel differs")
    spec = find_spec("pycolmap")
    require(spec is not None and spec.origin, "Pinned PyCOLMAP is unavailable; CPU reconstruction blocked")
    package_parent = Path(spec.origin).resolve().parent.parent
    with ZipFile(wheel) as archive:
        for entry in archive.infolist():
            if entry.filename.startswith("pycolmap/") and not entry.is_dir():
                require(digest(package_parent / entry.filename) == sha256(archive.read(entry)).hexdigest(),
                        "Loaded PyCOLMAP package differs from pinned wheel")


def run(args):
    os.environ["OMP_NUM_THREADS"] = str(THREADS)
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
    authenticate_pycolmap(args.wheel)
    import numpy as np
    import pycolmap as pc

    started = perf_counter()
    require(pc.__version__ == PYCOLMAP_VERSION, "Unexpected PyCOLMAP version after authentication")
    require(args.images.name == "images_2" and not args.images.is_symlink(), "Unexpected training image variant")
    names = split(args.manifest)
    args.output.mkdir()
    stage = "protocol"
    try:
        write_stage(args.output / "protocol.json", phase=PHASE, phase325_manifest_sha256=MANIFEST_SHA256,
                    runner_sha256=digest(Path(__file__)), wheel_sha256=WHEEL_SHA256, pycolmap=pc.__version__,
                    numpy=np.__version__, cpu_threads=THREADS, seed=SEED, max_image_size=1600,
                    features=4096, sequential_overlap=12, quadratic_overlap=True, loop_detection=False,
                    multiple_models=True, max_global_ba_iterations=35,
                    max_mapping_seconds=args.mapping_limit, source_pose_seed=False, source_map_reads=0)
        stage = "staging"
        images = args.output / "train_images"
        records = stage_images(args.images, images, names)
        write_stage(args.output / "staged.json", training_views=records,
                    elapsed_seconds=perf_counter() - started)
        stage = "features"
        database = args.output / "training.db"
        pc.set_random_seed(SEED)
        extraction = pc.FeatureExtractionOptions(max_image_size=1600, num_threads=THREADS, use_gpu=False)
        extraction.sift.max_num_features = 4096
        pc.extract_features(str(database), str(images), image_names=names,
                            camera_mode=pc.CameraMode.SINGLE, camera_model="PINHOLE",
                            extraction_options=extraction, device=pc.Device.cpu)
        write_stage(args.output / "features.json", database_sha256=digest(database),
                    elapsed_seconds=perf_counter() - started)
        stage = "matching"
        matching = pc.FeatureMatchingOptions(num_threads=THREADS, use_gpu=False)
        pair_options = pc.SequentialPairingOptions(overlap=12, quadratic_overlap=True,
                                                  loop_detection=False, num_threads=THREADS)
        pc.match_sequential(str(database), matching_options=matching, pairing_options=pair_options,
                            device=pc.Device.cpu)
        database_receipt = database_inventory(database, names)
        db_sha = digest(database)
        write_stage(args.output / "matched.json", database_sha256=db_sha, **database_receipt,
                    elapsed_seconds=perf_counter() - started)
        stage = "mapping"
        models = args.output / "models"
        models.mkdir()
        mapping = pc.IncrementalPipelineOptions(num_threads=THREADS, random_seed=SEED, ba_use_gpu=False,
                                               multiple_models=True, ba_global_max_num_iterations=35,
                                               max_runtime_seconds=args.mapping_limit)
        maps = pc.incremental_mapping(str(database), str(images), str(models), options=mapping)
        require(maps, "No registered map")
        choice = min(maps, key=lambda key: (-maps[key].num_reg_images(), -maps[key].num_points3D(), key))
        reconstruction = maps[choice]
        output_model = args.output / "sparse" / "0"
        output_model.mkdir(parents=True)
        reconstruction.write(str(output_model))
        stage = "map validation"
        geometry = model_inventory(np, reconstruction, names)
        require(digest(database) == db_sha, "Mapping changed the authenticated feature database")
        hashes = {entry.name: digest(entry) for entry in sorted(output_model.iterdir()) if entry.is_file()}
        require({"cameras.bin", "images.bin", "points3D.bin"} <= set(hashes), "Incomplete map files")
        complete = (geometry["registered_names"] == names and geometry["points"] >= 4096
                    and geometry["single_camera_tracks"] == 0)
        write_stage(args.output / "receipt.json", phase=PHASE, status="PASS" if complete else "INCOMPLETE",
                    phase325_manifest_sha256=MANIFEST_SHA256, training_views=records,
                    database_sha256=db_sha, model_files_sha256=hashes, database_inventory=database_receipt,
                    model_sizes={str(key): model.num_reg_images() for key, model in sorted(maps.items())},
                    selected_model=choice, source_map_reads=0, source_pose_seed=False,
                    heldout_image_reads=0, fit_device="CPU only", elapsed_seconds=perf_counter() - started,
                    **geometry)
        print(f"Room map registered {len(geometry['registered_names'])}/255 with {geometry['points']} points.",
              flush=True)
        return 0 if complete else 1
    except BaseException as error:
        write_stage(args.output / "failure.json", phase=PHASE, status="FAILED", stage=stage,
                    error_type=type(error).__name__, elapsed_seconds=perf_counter() - started)
        raise


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("images", "manifest", "wheel", "output"):
        cli.add_argument("--" + name, required=True, type=Path)
    cli.add_argument("--mapping-limit", type=int, default=1800)
    args = cli.parse_args()
    require(60 <= args.mapping_limit <= 3600, "Mapping deadline must be within 60 to 3600 seconds")
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
