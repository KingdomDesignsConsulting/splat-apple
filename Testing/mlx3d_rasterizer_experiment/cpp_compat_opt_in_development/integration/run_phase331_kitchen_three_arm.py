"""Bind Kitchen's train-only map to the frozen three-arm development screen."""

from contextlib import contextmanager
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from phase295_prepare_sh0 import prepare
from prepare_phase327_room_inputs import CORE, PHASE230_OBJECTIVE
from qualification_common import HERE, digest, write_report
from run_phase192_training import digest_arrays
from run_phase231_foundation import campaign
import run_phase327_room_three_arm as room

STAGE = "331"
SPLIT = room.DOC / "phase328_kitchen_metadata_split.json"
SPLIT_SHA = "9852514bfa8cad69bd78e760749eda4ad20c894e4d650803c0d8afa38f94fdaa"
CONTRACT = "phase291_320/PHASE331_KITCHEN_THREE_ARM_CONTRACT.md"
PINS = {
    **room.PINS,
    "run_phase327_room_three_arm.py": "cb257489b33c6547d0f84db98ed07eac818bae78060b02a1cc2c1cd91a48736b",
    "prepare_phase327_room_inputs.py": "662526a4caa210c801503ab3ccb516e07bb6de37c40d42f671cfc50907bfaa75",
    "phase295_prepare_sh0.py": "26a05dec1f60363fe6720b7a1ef06eee52d500a73eab2f633590b3296ea29889",
    "phase291_320/PHASE327_ROOM_THREE_ARM_CONTRACT.md": "c9cf9d3d59bec89e893af326ac925bfddc2d80f646c7fe430d2a7503e8fb80d0",
}


def cohort():
    room.check(digest(SPLIT) == SPLIT_SHA, "Frozen Kitchen role metadata differs")
    views = json.loads(SPLIT.read_text())["views"]
    names = {role: sorted(r["name"] for r in views if r["role"] == role) for role in ("train", "dev", "final")}
    room.check(len(views) == len({v["name"] for v in views}) == 279 and
               [len(names[r]) for r in names] == [255, 12, 12] and
               all(Path(name).name == name for role in names.values() for name in role),
               "Unexpected Kitchen evaluation split")
    return names


def check_sources():
    room.verify_sources()
    room.check(all(digest(HERE / path) == expected for path, expected in PINS.items()), "Pinned training source differs")


def bind_protocol(args):
    names = cohort()
    map_path = args.map_run / "receipt.json"
    dev_path = args.development_receipt
    room.check(digest(map_path) == args.map_receipt_sha256 and digest(dev_path) == args.development_receipt_sha256,
               "Reviewed Kitchen receipt changed")
    training, localized = (json.loads(p.read_text()) for p in (map_path, dev_path))
    room.check(training["phase"] == 329 and localized["phase"] == 330 and localized["map_phase"] == 329 and
               training["status"] == localized["status"] == "PASS" and
               training["phase328_manifest_sha256"] == localized["phase328_manifest_sha256"] == SPLIT_SHA and
               training["source_map_reads"] == training["heldout_image_reads"] == training["single_camera_tracks"] == 0
               and training["source_pose_seed"] is False and training["points"] >= 4096
               and localized["dev_reads"] == 12 and localized["final_reads"] == 0
               and localized["calibration_refined"] is False and localized["legacy_pose_or_calibration_seed"] is False
               and localized["map_receipt_sha256"] == args.map_receipt_sha256
               and training["database_sha256"] == localized["database_sha256"] == digest(args.map_run / "training.db"),
               "Kitchen train-only map or fixed development localization is unqualified")

    sparse = args.map_run / "sparse/0"
    model = training["model_files_sha256"]
    room.check(model == localized["map_files_sha256"] and set(CORE) <= set(model) and
               all(Path(name).name == name and (sparse / name).is_file() and not (sparse / name).is_symlink()
                   and digest(sparse / name) == expected for name, expected in model.items()), "Sparse model differs")
    image_rows = training["training_views"]
    pose_rows = training["training_poses"]
    poses = {r["name"]: r for r in pose_rows}
    room.check(training["registered_names"] == [r["name"] for r in image_rows] == names["train"] and
               sorted(poses) == names["train"] and len(pose_rows) == 255, "Train-only registration differs")
    camera = training["camera"]
    room.check(camera["model"] == "PINHOLE", "Expected a train-only PINHOLE calibration")
    views = []
    for image in image_rows:
        name = image["name"]
        room.check(digest(args.map_run / "train_images" / name) == image["sha256"], "Staged training image differs")
        pose = poses[name]
        views.append(dict(name=name, role="train", sha256=image["sha256"], image_size=camera["size"],
                          intrinsics=camera["params"], qvec=pose["qvec"], tvec=pose["tvec"]))
    poses = localized["poses"]
    room.check(sorted(poses) == names["dev"], "Development pose cohort differs")
    for name in names["dev"]:
        pose = poses[name]
        room.check(pose["name"] == name and pose["role"] == "dev" and pose["model"] == "PINHOLE" and
                   pose["image_size"] == camera["size"] and pose["intrinsics"] == camera["params"],
                   "Development localization changed the training calibration")
        views.append({key: pose[key] for key in ("name", "role", "sha256", "image_size", "intrinsics", "qvec", "tvec")})
    views.extend(dict(name=name, role="final") for name in names["final"])
    return sparse, dict(
        protocol_version=1, scene="Mip-NeRF 360 Kitchen", split_sha256=SPLIT_SHA,
        map_sha256={key: model[key] for key in CORE}, map_receipt_sha256=args.map_receipt_sha256,
        development_receipt_sha256=args.development_receipt_sha256, views=views,
        settings=dict(size=[256, 192], seeds=list(room.SEEDS), sampler="cycle training records in filename order",
                      objective_reference=PHASE230_OBJECTIVE),
    )


def prepare_inputs(args):
    check_sources()
    sparse, protocol = bind_protocol(args)
    args.out.mkdir()
    protocol_path = args.out / "protocol.json"
    write_report(protocol_path, protocol)
    images = Path(os.environ["KITCHEN_IMAGES_2"])
    bundles = {}
    for seed in room.SEEDS:
        folder = args.out / f"seed-{seed}"
        folder.mkdir()
        prepare(SimpleNamespace(sparse=sparse, images=images, protocol=protocol_path, seed=seed), folder)
        receipt_path = folder / "receipt.json"
        record = json.loads(receipt_path.read_text())
        room.check(record["final_reads"] == 0, "Final cohort left its sealed scope")
        with np.load(folder / "initial_state.npz", allow_pickle=False) as arrays:
            cloud = digest_arrays(np, [arrays["landmark_ids"], arrays["means"]])
        bundles[str(seed)] = dict(receipt_sha256=digest(receipt_path),
                                  initial_state_sha256=record["initial_state_sha256"], cloud_sha256=cloud)
    receipt = dict(
        phase=331, status="PASS", split_sha256=SPLIT_SHA, protocol_sha256=digest(protocol_path),
        map_sha256=protocol["map_sha256"], map_receipt_sha256=args.map_receipt_sha256,
        development_receipt_sha256=args.development_receipt_sha256, final_reads=0, bundles=bundles,
    )
    destination = args.out / "receipt.json"
    write_report(destination, receipt)
    print(json.dumps(dict(receipt_sha256=digest(destination), **receipt), indent=2))


def inputset():
    base = Path(os.environ["KITCHEN_PHASE331_INPUTS"]).resolve(strict=True)
    expected = os.environ["KITCHEN_PHASE331_INPUTS_SHA256"]
    receipt, protocol = base / "receipt.json", base / "protocol.json"
    room.check(digest(receipt) == expected, "Prepared Kitchen input receipt differs")
    spec = json.loads(receipt.read_text())
    room.check(spec["phase"] == 331 and spec["status"] == "PASS" and spec["split_sha256"] == SPLIT_SHA
               and spec["final_reads"] == 0 and set(spec["bundles"]) == set(map(str, room.SEEDS))
               and spec["protocol_sha256"] == digest(protocol), "Unexpected prepared Kitchen inputset")
    choices = cohort()
    views = json.loads(protocol.read_text())["views"]
    expected_roles = {name: role for role, names in choices.items() for name in names}
    room.check(len(views) == 279 and {r["name"]: r["role"] for r in views} == expected_roles and
               all(set(r) == {"name", "role"} for r in views if r["role"] == "final"),
               "Kitchen participant or final view roles changed")
    return base, protocol, spec


def jobs(stage):
    check_sources()
    room.check(stage == STAGE, "Unexpected Kitchen stage")
    _, _, spec = inputset()
    return [
        dict(stage=stage, kind="real", workload="kitchen", density="4096x256x192", block=block, mode=arm,
             position=position, seed=seed, steps=600, gpu_ceiling=35, protocol_sha256=spec["protocol_sha256"],
             inputset_sha256=os.environ["KITCHEN_PHASE331_INPUTS_SHA256"],
             input_receipt_sha256=spec["bundles"][str(seed)]["receipt_sha256"],
             init_sha256=spec["bundles"][str(seed)]["initial_state_sha256"],
             cloud_sha256=spec["bundles"][str(seed)]["cloud_sha256"])
        for block, seed in enumerate(room.SEEDS)
        for position, arm in enumerate(room.ARMS[block:] + room.ARMS[:block])
    ]


def view_sets(protocol):
    views = json.loads(protocol.read_text())["views"]
    train, dev = (sorted((r for r in views if r["role"] == role), key=lambda r: r["name"]) for role in ("train", "dev"))
    room.check((len(train), len(dev)) == (255, 12), "Unexpected Kitchen training or development cohort")
    return train, dev


def prepared(np_module, job):
    base, protocol, spec = inputset()
    folder = base / f'seed-{job["seed"]}'
    receipt, arrays = folder / "receipt.json", folder / "initial_state.npz"
    room.check(digest(receipt) == job["input_receipt_sha256"] and digest(arrays) == job["init_sha256"],
               "Kitchen prepared input changed")
    record = json.loads(receipt.read_text())
    room.check(record["protocol_sha256"] == job["protocol_sha256"] and record["seed"] == job["seed"] and
               record["map_sha256"] == spec["map_sha256"] and [record["train"], record["dev"]] == [255, 12]
               and record["selected"] == 4096 and record["size"] == [256, 192]
               and record["initial_state_sha256"] == job["init_sha256"] and record["final_reads"] == 0,
               "Unexpected Kitchen prepared input")
    with np_module.load(arrays, allow_pickle=False) as payload:
        cloud = digest_arrays(np_module, [payload["landmark_ids"], payload["means"]])
    train, dev = view_sets(protocol)
    room.check(cloud == job["cloud_sha256"] and record["camera_order"] == [r["name"] for r in train+dev],
               "Kitchen cloud identity or preparation order differs")
    return folder, protocol, record


@contextmanager
def kitchen_inputs():
    # Bind only the scene identity and fixture adapters in this process.
    # The Phase 327 worker and Phase 296 loop continue to own training and recovery.
    with (
        patch.object(room, "STAGE", STAGE),
        patch.object(room, "inputset", inputset),
        patch.object(room, "jobs", jobs),
        patch.object(room, "view_sets", view_sets),
        patch.object(room, "prepared", prepared),
        patch.dict(os.environ, {"ROOM_IMAGES_2": os.environ["KITCHEN_IMAGES_2"]}),
    ):
        yield


def summarize(rows, stage):
    with patch.object(room, "jobs", jobs):
        return room.summarize(rows, stage)


def main():
    cli = room.parser()
    modes = cli.add_mutually_exclusive_group()
    modes.add_argument("--prepare", action="store_true")
    modes.add_argument("--cpu-preflight", action="store_true")
    cli.add_argument("--map-run", type=Path)
    cli.add_argument("--development-receipt", type=Path)
    cli.add_argument("--map-receipt-sha256")
    cli.add_argument("--development-receipt-sha256")
    args = cli.parse_args()
    if args.worker:
        with kitchen_inputs():
            return room.worker(args)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.prepare:
        if not all((args.map_run, args.development_receipt, args.map_receipt_sha256, args.development_receipt_sha256)):
            cli.error("Preparation needs both entire reviewed receipts and the Phase 329 run directory")
        prepare_inputs(args)
        return 0
    if args.cpu_preflight:
        with kitchen_inputs():
            result = room.cpu_preflight()
        write_report(args.out, result)
        return 0
    return campaign(args, STAGE, Path(__file__).name, jobs, summarize, (
        *room.SOURCES, CONTRACT, *PINS, "run_phase295_control.py", "run_phase297_replay.py",
        "run_phase323_population_resume.py", "phase291_320/control_pins.json", "phase291_320/wheels.json",
        "phase291_320/phase328_kitchen_metadata_split.json",
    ))


if __name__ == "__main__":
    sys.exit(main())
