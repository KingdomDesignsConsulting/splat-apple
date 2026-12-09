"""Rematch the frozen Room training-only features once with wider overlap."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
from shutil import copyfile
import sqlite3
from time import perf_counter

import run_phase326_room_train_map as original
from recover_phase326_sqlite_header import ORIGINAL_SHA256, prove_header_only


OVERLAP = 24
MAPPING_LIMIT = 1800
INITIAL_DB_SHA256 = "54ac77e7196fec24d0e2ce8a5b6a3c83e5d1262837710076f34c390248b73e55"
INITIAL_MUTATED_DB_SHA256 = "db322cc805d886b8951fda9ad46520d59eeb0af2a4577d74a433aaec55ab4a7c"
INITIAL_PINS = {
    "protocol.json": "57ebddeca3cc506daa172045ffcba999f5fe0d2558c2526773e7976fc4b9bf6f",
    "staged.json": "72318c15909fc5566ab98ef8f731f6652456cdb87b5351d7d918d01070395d1c",
    "matched.json": "35622e680ed3ad10ae0fada7759341b0bb383bce53692fd4810bf2ff37dab64c",
    "failure.json": "93e8068a4d3e1316cc3da717a549e04df4c80b5782b9890bd59ece8c9717a7ed",
    "models/0/images.bin": "1a5e8edaa31bcfba44ba40d46955dc0e5c880f58db0a7568d92b0f6bda15dbcc",
    "models/1/images.bin": "e7a31b4b57f1cb931d68471f5f6df6890ecf0c03b66b0676adc13c352cc95930",
}
INITIAL_LOG_SHA256 = "b9ddbb4d03d0820caaab508a90444c806bfa598cee57418559667a9ab6c91e49"
HEADER_RECOVERY_LOG_SHA256 = "4dc28d5296523c0348925369e266e47dccb7491b38dab88021b587531a098f48"


def require_empty_wal(database):
    wal = database.with_name(database.name + "-wal")
    original.require(not wal.exists() or wal.stat().st_size == 0,
                     "Database has uncheckpointed WAL content")


def retained_pairs(initial, updated):
    """Verify existing matches and two-view geometries survived, including zero rows."""
    totals = {}
    old_uri = initial.resolve().as_uri() + "?mode=ro&immutable=1"
    new_uri = updated.resolve().as_uri() + "?mode=ro&immutable=1"
    with sqlite3.connect(old_uri, uri=True) as old, sqlite3.connect(new_uri, uri=True) as new:
        for table in ("matches", "two_view_geometries"):
            rows = list(old.execute(f"SELECT * FROM {table} ORDER BY pair_id"))
            for row in rows:
                candidate = new.execute(f"SELECT * FROM {table} WHERE pair_id = ?", (row[0],)).fetchone()
                original.require(candidate == row, "The wider schedule changed an original matched pair")
            totals[table] = len(rows)
    return totals


def feature_digest(database):
    """Hash row identities, shapes and BLOB bytes in both feature tables."""
    hashes = {}
    with sqlite3.connect(database.resolve().as_uri() + "?mode=ro&immutable=1", uri=True) as db:
        for table in ("keypoints", "descriptors"):
            h = sha256()
            for image_id, rows, cols, blob in db.execute(f"SELECT * FROM {table} ORDER BY image_id"):
                h.update(f"{image_id},{rows},{cols},{len(blob)}\n".encode("ascii"))
                h.update(blob)
            hashes[table] = h.hexdigest()
    return hashes


def run(args):
    os.environ["OMP_NUM_THREADS"] = str(original.THREADS)
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
    original.authenticate_pycolmap(args.wheel)
    import numpy as np
    import pycolmap as pc

    start = perf_counter()
    require = original.require
    digest = original.digest
    receipt = original.write_stage
    source = args.original_run
    require(pc.__version__ == original.PYCOLMAP_VERSION and digest(Path(original.__file__)) == ORIGINAL_SHA256,
            "Original runner or PyCOLMAP source differs")
    require(all(digest(source / name) == sha for name, sha in INITIAL_PINS.items())
            and digest(source.with_suffix(".log")) == INITIAL_LOG_SHA256
            and digest(source.with_suffix(".recovery.log")) == HEADER_RECOVERY_LOG_SHA256,
            "Original Phase 326 failure records differ")
    names = original.split(args.manifest)
    initial_db = source / "training.db"
    require_empty_wal(initial_db)
    proof = prove_header_only(initial_db, INITIAL_DB_SHA256)
    require(proof["post_mapping_sha256"] == INITIAL_MUTATED_DB_SHA256, "Original retained database differs")
    old_features = feature_digest(initial_db)
    initial_inventory = original.database_inventory(initial_db, names)
    args.output.mkdir()
    stage = "protocol"
    try:
        receipt(args.output / "protocol.json", phase=326, repair="overlap-24", cpu_threads=original.THREADS,
                runner_sha256=digest(Path(__file__)), original_runner_sha256=ORIGINAL_SHA256,
                phase325_manifest_sha256=original.MANIFEST_SHA256, initial_header_proof=proof,
                initial_pins=INITIAL_PINS, initial_log_sha256=INITIAL_LOG_SHA256,
                initial_recovery_log_sha256=HEADER_RECOVERY_LOG_SHA256,
                wheel_sha256=original.WHEEL_SHA256, pycolmap=pc.__version__, numpy=np.__version__,
                changes=dict(sequential_overlap=[12, OVERLAP]), initial_feature_hashes=old_features,
                map_seed=original.SEED, max_global_ba_iterations=35, mapping_limit_seconds=MAPPING_LIMIT,
                source_map_reads=0, source_pose_seed=False, heldout_image_reads=0)
        stage = "staging"
        images = args.output / "train_images"
        staged = original.stage_images(source / "train_images", images, names)
        require(staged == json.loads((source / "staged.json").read_text())["training_views"],
                "Training pixel identities differ")
        receipt(args.output / "staged.json", training_views=staged, elapsed_seconds=perf_counter() - start)
        stage = "matching"
        database = args.output / "training.db"
        copyfile(initial_db, database)
        require(digest(database) == INITIAL_MUTATED_DB_SHA256, "Database copy differs")
        pc.set_random_seed(original.SEED)
        matching = pc.FeatureMatchingOptions(num_threads=original.THREADS, use_gpu=False)
        pairs = pc.SequentialPairingOptions(overlap=OVERLAP, quadratic_overlap=True, loop_detection=False,
                                             num_threads=original.THREADS)
        pc.match_sequential(str(database), matching_options=matching, pairing_options=pairs, device=pc.Device.cpu)
        require_empty_wal(database)
        inventory = original.database_inventory(database, names)
        retained = retained_pairs(initial_db, database)
        require(feature_digest(database) == old_features
                and inventory["pairs"]["two_view_geometries"]["rows"] >
                initial_inventory["pairs"]["two_view_geometries"]["rows"], "Feature identity or widened matching failed")
        db_sha = digest(database)
        receipt(args.output / "matched.json", database_sha256=db_sha, feature_hashes=old_features,
                original_pair_rows_retained=retained, **inventory, elapsed_seconds=perf_counter() - start)
        stage = "mapping"
        mapping_db = args.output / "mapping-input.db"
        copyfile(database, mapping_db)
        require(digest(mapping_db) == db_sha, "Mapping database copy differs")
        maps_dir = args.output / "models"
        maps_dir.mkdir()
        options = pc.IncrementalPipelineOptions(num_threads=original.THREADS, random_seed=original.SEED, ba_use_gpu=False,
                                              multiple_models=True, ba_global_max_num_iterations=35,
                                              max_runtime_seconds=MAPPING_LIMIT)
        maps = pc.incremental_mapping(str(mapping_db), str(images), str(maps_dir), options=options)
        require(maps, "No train-only reconstruction")
        chosen = min(maps, key=lambda key: (-maps[key].num_reg_images(), -maps[key].num_points3D(), key))
        reconstruction = maps[chosen]
        destination = args.output / "sparse" / "0"
        destination.mkdir(parents=True)
        reconstruction.write(str(destination))
        stage = "map validation"
        require_empty_wal(mapping_db)
        map_db_after = digest(mapping_db)
        header_proof = prove_header_only(mapping_db, db_sha) if map_db_after != db_sha else None
        require(digest(database) == db_sha, "Immutable training DB changed")
        hashes = {entry.name: digest(entry) for entry in sorted(destination.iterdir()) if entry.is_file()}
        require({"cameras.bin", "images.bin", "points3D.bin"} <= set(hashes), "Incomplete trained map")
        geometry = original.model_inventory(np, reconstruction, names)
        complete = (geometry["registered_names"] == names and geometry["points"] >= 4096
                    and geometry["single_camera_tracks"] == 0)
        receipt(args.output / "receipt.json", phase=326, status="PASS" if complete else "INCOMPLETE",
                receipt_kind="overlap-24 repaired training-only map",
                phase325_manifest_sha256=original.MANIFEST_SHA256, training_views=staged,
                database_sha256=db_sha, database_inventory=inventory, model_files_sha256=hashes,
                original_database_sha256=INITIAL_MUTATED_DB_SHA256, feature_hashes=old_features,
                original_pair_rows_retained=retained,
                mapper_database_sha256=map_db_after, mapper_database_header_proof=header_proof,
                selected_model=chosen, model_sizes={str(key): model.num_reg_images() for key, model in sorted(maps.items())},
                reprojection_mean_pixels=float(reconstruction.compute_mean_reprojection_error()),
                point_error_p95_pixels=float(np.quantile([p.error for p in reconstruction.points3D.values()], .95)),
                fit_device="CPU only", source_map_reads=0, source_pose_seed=False, heldout_image_reads=0,
                elapsed_seconds=perf_counter() - start, **geometry)
        print(f"Overlap-24 map registered {len(geometry['registered_names'])}/255 with {geometry['points']} points.",
              flush=True)
        return 0 if complete else 1
    except BaseException as error:
        receipt(args.output / "failure.json", phase=326, status="FAILED", stage=stage,
                error_type=type(error).__name__, elapsed_seconds=perf_counter() - start)
        raise


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("original-run", "manifest", "wheel", "output"):
        cli.add_argument("--" + name, required=True, type=Path)
    return run(cli.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
