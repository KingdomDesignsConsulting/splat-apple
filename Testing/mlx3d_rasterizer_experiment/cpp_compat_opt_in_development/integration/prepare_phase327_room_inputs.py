"""Bind accepted Room map and development localization to Phase 295-style private input bundles."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from phase295_prepare_sh0 import digest, prepare, require
from run_phase192_training import digest_arrays
from run_phase327_room_three_arm import SEEDS, SPLIT, SPLIT_SHA

CORE = ("cameras.bin", "images.bin", "points3D.bin")
PHASE230_OBJECTIVE = "2aed0f9d5977ec06f3000fa606b9ffd6970b0906"


def bind_protocol(args):
    require(digest(SPLIT) == SPLIT_SHA, "Frozen Room role metadata differs")
    rows = json.loads(SPLIT.read_text())["views"]
    names = {role: sorted(r["name"] for r in rows if r["role"] == role) for role in ("train", "dev", "final")}
    require([len(names[r]) for r in ("train", "dev", "final")] == [255, 15, 41], "Unexpected Room split")
    require(all(Path(name).name == name for role in names.values() for name in role), "Unexpected filename")

    map_path = args.map_run / "receipt.json"
    dev_path = args.map_run / "development_localization.json"
    require(digest(map_path) == args.map_receipt_sha256 and digest(dev_path) == args.development_receipt_sha256,
            "Reviewed Phase 326 receipt changed")
    training = json.loads(map_path.read_text())
    localized = json.loads(dev_path.read_text())
    require(training["phase"] == localized["phase"] == 326 and
            training["status"] == localized["status"] == "PASS" and
            training["source_map_reads"] == training["heldout_image_reads"] == 0 and
            training["source_pose_seed"] is False and training["single_camera_tracks"] == 0 and
            training["points"] >= 4096 and localized["final_reads"] == 0 and
            localized["calibration_refined"] is False and localized["legacy_pose_or_calibration_seed"] is False and
            training["phase325_manifest_sha256"] == localized["phase325_manifest_sha256"] == SPLIT_SHA and
            localized["map_receipt_sha256"] == args.map_receipt_sha256 and
            training["database_sha256"] == localized["database_sha256"] == digest(args.map_run / "training.db"),
            "Phase 326 map or localization identity differs")

    sparse = args.map_run / "sparse/0"
    model = training["model_files_sha256"]
    require(all(Path(name).name == name for name in model) and
            model == localized["map_files_sha256"] and set(CORE) <= set(model) and
            all((sparse / name).is_file() and not (sparse / name).is_symlink()
                and digest(sparse / name) == value for name, value in model.items()),
            "Training-only sparse model differs")

    image_inventory = training["training_views"]
    train_pose = training["training_poses"]
    pose_map = {v["name"]: v for v in train_pose}
    require(training["registered_names"] == names["train"] and
            [r["name"] for r in image_inventory] == names["train"] and sorted(pose_map) == names["train"] and
            len(train_pose) == len(names["train"]), "Room registration differs from train-only inventory")
    camera = training["camera"]
    require(camera["model"] == "PINHOLE", "Expected a calibrated training PINHOLE camera")
    for r in image_inventory:
        require(digest(args.map_run / "train_images" / r["name"]) == r["sha256"],
                "Staged train-only image differs")
    rows = [
        dict(name=r["name"], role="train", sha256=r["sha256"], image_size=camera["size"],
             intrinsics=camera["params"], qvec=pose_map[r["name"]]["qvec"], tvec=pose_map[r["name"]]["tvec"])
        for r in image_inventory
    ]

    poses = localized["poses"]
    require(sorted(poses) == names["dev"], "Development pose cohort differs")
    for name in names["dev"]:
        record = poses[name]
        require(record["name"] == name and record["role"] == "dev" and record["model"] == "PINHOLE"
                and record["image_size"] == camera["size"] and record["intrinsics"] == camera["params"],
                "Unexpected development pose or calibration")
        rows.append({key: record[key] for key in ("name", "sha256", "image_size", "intrinsics", "qvec", "tvec")}
                    | {"role": "dev"})
    rows.extend(dict(name=name, role="final") for name in names["final"])
    map_sha256 = {key: model[key] for key in CORE}
    return sparse, dict(
        protocol_version=1, scene="Mip-NeRF 360 Room", split_sha256=SPLIT_SHA,
        map_sha256=map_sha256, map_receipt_sha256=args.map_receipt_sha256,
        development_receipt_sha256=args.development_receipt_sha256, views=rows,
        settings=dict(size=[256, 192], seeds=list(SEEDS), sampler="cycle training records in filename order",
                      objective_reference=PHASE230_OBJECTIVE),
    )


def run(args):
    sparse, protocol = bind_protocol(args)
    args.out.mkdir()
    protocol_path = args.out / "protocol.json"
    protocol_path.write_text(json.dumps(protocol, indent=2, allow_nan=False) + "\n")
    bundles = {}
    for seed in SEEDS:
        output = args.out / f"seed-{seed}"
        output.mkdir()
        spec = SimpleNamespace(sparse=sparse, images=args.images, protocol=protocol_path, seed=seed)
        prepare(spec, output)
        receipt_path = output / "receipt.json"
        record = json.loads(receipt_path.read_text())
        require(record["final_reads"] == 0, "Final cohort left its sealed scope")
        with np.load(output / "initial_state.npz", allow_pickle=False) as arrays:
            cloud = digest_arrays(np, [arrays["landmark_ids"], arrays["means"]])
        bundles[str(seed)] = dict(receipt_sha256=digest(receipt_path),
                                  initial_state_sha256=record["initial_state_sha256"], cloud_sha256=cloud)
    receipt = dict(
        phase=327, status="PASS", split_sha256=SPLIT_SHA, protocol_sha256=digest(protocol_path),
        map_sha256=protocol["map_sha256"], map_receipt_sha256=args.map_receipt_sha256,
        development_receipt_sha256=args.development_receipt_sha256, final_reads=0, bundles=bundles,
    )
    receipt_path = args.out / "receipt.json"
    receipt_path.write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n")
    print(json.dumps(dict(receipt_sha256=digest(receipt_path), **receipt), indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--map-run", type=Path, required=True)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--map-receipt-sha256", required=True)
    parser.add_argument("--development-receipt-sha256", required=True)
    parser.add_argument("--out", type=Path, required=True)
    run(parser.parse_args())
