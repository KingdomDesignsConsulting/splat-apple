"""Authenticate the original Room map after a header-only SQLite counter change."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import struct
from time import perf_counter

import run_phase326_room_train_map as original


ORIGINAL_SHA256 = "c7c0c65a487db4ee629c3b55ba15b05ad0c4c2e65187dd10b6ffeab559c81338"
SQLITE_COUNTERS = (24, 92)


def prove_header_only(path, old_sha):
    """Require exact preservation outside the two SQLite version counters."""
    with path.open("rb") as stream:
        native_header = stream.read(100)
        original.require(len(native_header) == 100 and native_header.startswith(b"SQLite format 3\0"),
                         "Unexpected SQLite header")
        counters = [struct.unpack_from(">I", native_header, offset)[0] for offset in SQLITE_COUNTERS]
        original.require(counters[0] == counters[1] and counters[0] > 0,
                         "SQLite counters differ")
        adjusted = bytearray(native_header)
        for offset in SQLITE_COUNTERS:
            struct.pack_into(">I", adjusted, offset, counters[0] - 1)
        actual, initial = sha256(native_header), sha256(adjusted)
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            actual.update(block)
            initial.update(block)
    original.require(initial.hexdigest() == old_sha, "Adjusted SQLite file differs from the pre-map digest")
    return dict(
        offsets=list(SQLITE_COUNTERS), encoding="big-endian uint32",
        post_mapping_counters=counters, pre_mapping_counters=[counters[0] - 1] * 2,
        pre_mapping_sha256=old_sha, post_mapping_sha256=actual.hexdigest(),
        other_bytes_equal=True,
    )


def recover(run, manifest, wheel):
    started = perf_counter()
    original.require(original.digest(Path(original.__file__)) == ORIGINAL_SHA256, "Original runner identity differs")
    original.authenticate_pycolmap(wheel)
    import numpy as np
    import pycolmap as pc

    names = original.split(manifest)
    log = run.with_suffix(".log")
    failure = json.loads((run / "failure.json").read_text())
    protocol = json.loads((run / "protocol.json").read_text())
    original.require(failure["stage"] == "map validation" and failure["error_type"] == "ValueError"
                     and "Mapping changed the authenticated feature database" in log.read_text()
                     and protocol["runner_sha256"] == ORIGINAL_SHA256
                     and protocol["phase325_manifest_sha256"] == original.MANIFEST_SHA256
                     and protocol["source_map_reads"] == 0 and not protocol["source_pose_seed"],
                     "Not the expected preserved Phase 326 SQLite guard failure")
    database = run / "training.db"
    prior = json.loads((run / "matched.json").read_text())
    proof = prove_header_only(database, prior["database_sha256"])
    inventory = original.database_inventory(database, names)
    original.require(all(inventory[key] == prior[key] for key in inventory),
                     "Current training database inventory differs")

    records = json.loads((run / "staged.json").read_text())["training_views"]
    images = run / "train_images"
    original.require([row["name"] for row in records] == names
                     and sorted(entry.name for entry in images.iterdir()) == names
                     and all(not (images / row["name"]).is_symlink()
                             and original.digest(images / row["name"]) == row["sha256"] for row in records),
                     "Staged training pixels differ")
    model = run / "sparse" / "0"
    hashes = {entry.name: original.digest(entry) for entry in sorted(model.iterdir()) if entry.is_file()}
    original.require({"cameras.bin", "images.bin", "points3D.bin"} <= set(hashes), "Incomplete saved map")
    retained_models = {
        path.name: pc.Reconstruction(str(path)) for path in (run / "models").iterdir()
        if path.is_dir() and path.name.isascii() and path.name.isdecimal()
    }
    original.require(retained_models, "Missing original incremental mapper output")
    choice = min(retained_models, key=lambda key: (-retained_models[key].num_reg_images(),
                                                 -retained_models[key].num_points3D(), int(key)))
    selected = run / "models" / choice
    original.require(all((selected / name).is_file() and original.digest(selected / name) == value
                         for name, value in hashes.items()), "Saved map differs from selected mapper output")
    geometry = original.model_inventory(np, pc.Reconstruction(str(model)), names)
    complete = (geometry["registered_names"] == names and geometry["points"] >= 4096
                and geometry["single_camera_tracks"] == 0)
    original.require(complete, "Room coverage or point-track gate failed")
    original.require(original.digest(database) == proof["post_mapping_sha256"], "Raw SQLite bytes changed again")
    original.write_stage(
        run / "receipt.json", phase=original.PHASE, status="PASS",
        receipt_kind="recovered_from_original_header_only_sqlite_guard_failure",
        phase325_manifest_sha256=original.MANIFEST_SHA256, training_views=records,
        database_sha256=proof["post_mapping_sha256"], database_header_proof=proof,
        model_files_sha256=hashes, database_inventory=inventory,
        model_sizes={key: value.num_reg_images() for key, value in sorted(retained_models.items())},
        selected_model=int(choice), source_map_reads=0, source_pose_seed=False, heldout_image_reads=0,
        fit_device="CPU only", raw_failure_sha256=original.digest(run / "failure.json"),
        raw_run_log_sha256=original.digest(log), elapsed_seconds=failure["elapsed_seconds"],
        recovery_verify_seconds=perf_counter() - started, **geometry,
    )
    print(f"Authenticated {len(geometry['registered_names'])} Room poses and {geometry['points']} points.", flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--run", type=Path, required=True)
    cli.add_argument("--manifest", type=Path, required=True)
    cli.add_argument("--wheel", type=Path, required=True)
    args = cli.parse_args()
    recover(args.run, args.manifest, args.wheel)


if __name__ == "__main__":
    main()
