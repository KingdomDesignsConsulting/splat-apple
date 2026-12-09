"""Reconstruct the frozen Kitchen training cohort with a preregistered pair graph."""

import argparse
from collections import Counter
from contextlib import closing
from hashlib import sha256
import json
import os
from pathlib import Path
from shutil import copyfile
import sqlite3
from time import perf_counter

import run_phase326_room_train_map as shared
from recover_phase326_sqlite_header import ORIGINAL_SHA256, prove_header_only
from repair_phase326_room_overlap24 import feature_digest, require_empty_wal, retained_pairs


PHASE = 329
P328_MANIFEST_SHA256 = "9852514bfa8cad69bd78e760749eda4ad20c894e4d650803c0d8afa38f94fdaa"
MAPPING_LIMIT = 1800
QUADRATIC_GAPS = (1, 2, 4, 8, 16, 32, 64, 128)
LINEAR_OVERLAP = 8
EXTRA_GAPS = (3, 5, 6, 7)
require, digest = shared.require, shared.digest


def training_split(path):
    data = path.read_bytes()
    require(sha256(data).hexdigest() == P328_MANIFEST_SHA256, "Phase 328 cohort identity differs")
    manifest = json.loads(data)
    rows = manifest["views"]
    names = [row["name"] for row in rows]
    require(manifest["phase"] == 328 and manifest["image_variant"] == "images_2"
            and manifest["dataset_directory"] == "Scenes/360_v2/kitchen"
            and Counter(row["role"] for row in rows) == {"train": 255, "dev": 12, "final": 12}
            and len(names) == len(set(names)) and names == sorted(names)
            and all(Path(name).name == name and name not in ("", ".", "..") for name in names),
            "Kitchen image partition differs")
    return [row["name"] for row in rows if row["role"] == "train"]


def expected_pairs(ids, gaps):
    pairs = set()
    for gap in gaps:
        for left, right in zip(ids, ids[gap:]):
            a, b = sorted((left, right))
            pairs.add(a * shared.PAIR_FACTOR + b)
    return pairs


def audit_graph(database, names, gaps):
    """Verify the exact graph for both matcher tables without loading pixel data."""
    inventory = shared.database_inventory(database, names)
    uri = database.resolve().as_uri() + "?mode=ro&immutable=1"
    with closing(sqlite3.connect(uri, uri=True)) as db:
        rows = list(db.execute("SELECT image_id, name FROM images ORDER BY name"))
        require([name for _, name in rows] == names, "File order differs from the training cohort")
        ids = [i for i, _ in rows]
        expected = expected_pairs(ids, gaps)
        for table in ("matches", "two_view_geometries"):
            observed = {row[0] for row in db.execute(f"SELECT pair_id FROM {table}")}
            require(observed == expected, "Effective Kitchen graph differs from the preregistration")
    return inventory


def run(args):
    os.environ["OMP_NUM_THREADS"] = str(shared.THREADS)
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
    shared.authenticate_pycolmap(args.wheel)
    import numpy as np
    import pycolmap as pc

    began = perf_counter()
    require(pc.__version__ == shared.PYCOLMAP_VERSION
            and digest(Path(shared.__file__)) == ORIGINAL_SHA256, "Pinned reconstruction dependencies differ")
    require(args.images.name == "images_2" and args.images.parent.name == "kitchen"
            and not args.images.is_symlink(), "Wrong authorized Kitchen image variant")
    names = training_split(args.manifest)
    args.output.mkdir()
    stage = "protocol"
    try:
        shared.write_stage(
            args.output / "protocol.json", phase=PHASE, phase328_manifest_sha256=P328_MANIFEST_SHA256,
            runner_sha256=digest(Path(__file__)), shared_cpu_builder_sha256=ORIGINAL_SHA256,
            wheel_sha256=shared.WHEEL_SHA256, pycolmap=pc.__version__, numpy=np.__version__,
            cpu_threads=shared.THREADS, seed=shared.SEED, max_image_size=1600, sift_max_num_features=4096,
            quadratic_gaps=QUADRATIC_GAPS, linear_overlap=LINEAR_OVERLAP, extra_gaps=EXTRA_GAPS,
            multiple_models=True, max_global_ba_iterations=35, mapping_deadline_seconds=MAPPING_LIMIT,
            source_map_reads=0, source_pose_seed=False, heldout_image_reads=0,
        )
        stage = "staging"
        images = args.output / "train_images"
        train_rows = shared.stage_images(args.images, images, names)
        shared.write_stage(args.output / "staged.json", training_views=train_rows,
                           elapsed_seconds=perf_counter() - began)
        stage = "features"
        first_db = args.output / "quadratic.db"
        pc.set_random_seed(shared.SEED)
        features = pc.FeatureExtractionOptions(max_image_size=1600, num_threads=shared.THREADS, use_gpu=False)
        features.sift.max_num_features = 4096
        pc.extract_features(str(first_db), str(images), image_names=names,
                            camera_mode=pc.CameraMode.SINGLE, camera_model="PINHOLE",
                            extraction_options=features, device=pc.Device.cpu)
        require_empty_wal(first_db)
        feature_hashes = feature_digest(first_db)
        shared.write_stage(args.output / "features.json", database_sha256=digest(first_db),
                           feature_hashes=feature_hashes, elapsed_seconds=perf_counter() - began)
        stage = "quadratic matching"
        matching = pc.FeatureMatchingOptions(num_threads=shared.THREADS, use_gpu=False)
        quadratic = pc.SequentialPairingOptions(overlap=12, quadratic_overlap=True,
                                                 loop_detection=False, num_threads=shared.THREADS)
        pc.match_sequential(str(first_db), matching_options=matching, pairing_options=quadratic,
                            device=pc.Device.cpu)
        require_empty_wal(first_db)
        original_matches = audit_graph(first_db, names, QUADRATIC_GAPS)
        first_sha = digest(first_db)
        shared.write_stage(args.output / "quadratic.json", database_sha256=first_sha, **original_matches,
                           elapsed_seconds=perf_counter() - began)
        stage = "local linear matching"
        database = args.output / "training.db"
        copyfile(first_db, database)
        require(digest(database) == first_sha, "Matching database copy differs")
        local = pc.SequentialPairingOptions(overlap=LINEAR_OVERLAP, quadratic_overlap=False,
                                            loop_detection=False, num_threads=shared.THREADS)
        pc.match_sequential(str(database), matching_options=matching, pairing_options=local, device=pc.Device.cpu)
        require_empty_wal(database)
        inventory = audit_graph(database, names, (*QUADRATIC_GAPS, *EXTRA_GAPS))
        old_pairs = retained_pairs(first_db, database)
        require(old_pairs == {"matches": 1785, "two_view_geometries": 1785}
                and all(value["rows"] == 2784 for value in inventory["pairs"].values())
                and feature_digest(database) == feature_hashes, "Original features or pairs changed")
        db_sha = digest(database)
        shared.write_stage(args.output / "matched.json", **inventory, original_pair_rows_retained=old_pairs,
                           database_sha256=db_sha, feature_hashes=feature_hashes,
                           elapsed_seconds=perf_counter() - began)
        stage = "mapping"
        mapping_db = args.output / "mapping-input.db"
        copyfile(database, mapping_db)
        require(digest(mapping_db) == db_sha, "Immutable matching snapshot differs")
        models = args.output / "models"
        models.mkdir()
        options = pc.IncrementalPipelineOptions(num_threads=shared.THREADS, random_seed=shared.SEED, ba_use_gpu=False,
                                               multiple_models=True, ba_global_max_num_iterations=35,
                                               max_runtime_seconds=MAPPING_LIMIT)
        reconstructions = pc.incremental_mapping(str(mapping_db), str(images), str(models), options=options)
        require(reconstructions, "No mapped Kitchen training views")
        selection = min(reconstructions, key=lambda i: (-reconstructions[i].num_reg_images(),
                                                        -reconstructions[i].num_points3D(), i))
        selected = reconstructions[selection]
        final = args.output / "sparse" / "0"
        final.mkdir(parents=True)
        selected.write(str(final))
        stage = "map validation"
        require_empty_wal(mapping_db)
        post = digest(mapping_db)
        header = prove_header_only(mapping_db, db_sha) if post != db_sha else None
        require(digest(database) == db_sha and digest(first_db) == first_sha, "Immutable features or matches changed")
        hashes = {path.name: digest(path) for path in sorted(final.iterdir()) if path.is_file()}
        require({"cameras.bin", "images.bin", "points3D.bin"} <= set(hashes), "Incomplete Kitchen map")
        geometry = shared.model_inventory(np, selected, names)
        passed = (geometry["registered_names"] == names and geometry["points"] >= 4096
                  and geometry["single_camera_tracks"] == 0)
        shared.write_stage(
            args.output / "receipt.json", phase=PHASE, status="PASS" if passed else "INCOMPLETE",
            phase328_manifest_sha256=P328_MANIFEST_SHA256, training_views=train_rows, model_files_sha256=hashes,
            database_sha256=db_sha, database_inventory=inventory, feature_hashes=feature_hashes,
            original_pair_rows_retained=old_pairs, quadratic_database_sha256=first_sha,
            mapping_db_after_sha256=post, mapping_db_header_proof=header, selected_model=selection,
            model_sizes={str(i): m.num_reg_images() for i, m in sorted(reconstructions.items())},
            reprojection_mean_pixels=float(selected.compute_mean_reprojection_error()),
            point_error_p95_pixels=float(np.quantile([p.error for p in selected.points3D.values()], .95)),
            source_map_reads=0, source_pose_seed=False, heldout_image_reads=0, fit_device="CPU only",
            elapsed_seconds=perf_counter() - began, **geometry,
        )
        print(f"Kitchen training-only map registered {len(geometry['registered_names'])}/255 views with "
              f"{geometry['points']} points.", flush=True)
        return 0 if passed else 1
    except BaseException as error:
        shared.write_stage(args.output / "failure.json", phase=PHASE, status="FAILED", stage=stage,
                           error_type=type(error).__name__, elapsed_seconds=perf_counter() - began)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for prefix in ("images", "manifest", "wheel", "output"):
        parser.add_argument("--" + prefix, type=Path, required=True)
    return run(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
