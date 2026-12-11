"""Verify Kitchen development poses and the 640×480 training frame without pixels."""

import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import sys

import numpy as np

from phase295_prepare_sh0 import pose, raster_intrinsics
from qualification_common import HERE, ROOT, digest, write_report

sys.path.insert(0, str(ROOT))
from mlx_gs import preview_checkpoint as preview
from mlx_gs.prepared_train_streamed import open_prepared
from mlx_gs.training.practical_checkpoint import FIELDS

RESULTS = ROOT/"results/phase291-320"
DOC = HERE/"phase291_320"
V4 = "64eb50a790001b7ff89a0938ddbe3540e332ec8bd60b341538b8d70c7bb30b49"
P330 = "b4962f93957a4bec3c758a3e83805d7a62846c768de66f9b5f9d92a7776c828d"
P331 = "ffd67dce06e803fb52c1b1e6dc4e9304c6593e01be7a8e7ab59bbf6d2530f98f"
P341 = "d96f7d282d86cd1a1a84a718cdf0a6c3ebeafb78b116a25c434497de549434ac"
SIZE = (640, 480)


def check(condition, message):
    if not condition:
        raise ValueError(message)


def read(path, expected):
    return json.loads(preview.read_verified(path, expected, 1*2**20), object_pairs_hook=preview.unique_object)


def verify(phase331, localization, descriptor, prepared):
    dev_proof = read(DOC/"phase330_kitchen_development_readback.json", P330)
    proof = read(DOC/"phase331_kitchen_preflight_readback.json", P331)
    stream_proof = read(DOC/"phase341_streamed_fixture_readback.json", P341)
    roles = read(DOC/"phase328_kitchen_metadata_split.json", proof["split_sha256"])
    inputset = read(phase331/"receipt.json", proof["inputset_sha256"])
    protocol = read(phase331/"protocol.json", proof["protocol_sha256"])
    stored = read(localization, dev_proof["receipt_sha256"])
    native = read(prepared/"manifest.json", stream_proof["prepared_sha256"])
    check(dev_proof["status"] == proof["status"] == inputset["status"] == stored["status"] == "PASS" and
          stream_proof["status"] == "VERIFIED" and stored["phase"] == 330 and proof["phase"] == 331 and
          stored["dev_reads"] == dev_proof["accepted_poses"] == proof["dev_views"] == 12 and
          stored["final_reads"] == inputset["final_reads"] == stream_proof["final_reads"] == 0 and
          stored["calibration_refined"] is stored["legacy_pose_or_calibration_seed"] is False and
          stored["phase328_manifest_sha256"] == inputset["split_sha256"] == protocol["split_sha256"] == proof["split_sha256"] and
          stored["map_receipt_sha256"] == inputset["map_receipt_sha256"] ==
          protocol["map_receipt_sha256"] == stream_proof["map_receipt_sha256"] == proof["map_receipt_sha256"] and
          inputset["development_receipt_sha256"] == protocol["development_receipt_sha256"] ==
          proof["development_receipt_sha256"] == dev_proof["receipt_sha256"] and
          inputset["protocol_sha256"] == stream_proof["protocol_sha256"] == proof["protocol_sha256"] and
          stream_proof["phase331_inputset_sha256"] == proof["inputset_sha256"] and
          native["geometry_sha256"] == stream_proof["geometry_sha256"] and
          native["target_index_sha256"] == stream_proof["target_index_sha256"],
          "Kitchen cohort, map or streamed fixture provenance differs")

    role_by_name = {row["name"]: row["role"] for row in roles["views"]}
    check(len(role_by_name) == len(protocol["views"]) == 279 and
          role_by_name == {row["name"]: row["role"] for row in protocol["views"]},
          "Kitchen development protocol differs from the frozen role split")
    dev = [row for row in protocol["views"] if row["role"] == "dev"]
    train = [row for row in protocol["views"] if row["role"] == "train"]
    check(len(train) == 255 and len(dev) == 12 and set(stored["poses"]) == {row["name"] for row in dev} and
          all(all(stored["poses"][row["name"]][key] == value for key, value in row.items()) for row in dev),
          "Kitchen development camera records differ")
    bundle = proof["verified_seed_bundles"]["20402"]
    check(bundle == inputset["bundles"]["20402"] and bundle["initial_state_sha256"] == stream_proof["original_prepared_sha256"],
          "Kitchen seed-20402 bundle identities differ")
    seed = phase331/"seed-20402"
    normalization = read(seed/"receipt.json", bundle["receipt_sha256"])
    state = preview.read_verified(seed/"initial_state.npz", bundle["initial_state_sha256"], 8*2**20)
    check(normalization["camera_order"] == [row["name"] for row in train+dev] and
          normalization["role_order"] == ["train"]*255+["dev"]*12, "Kitchen normalized camera order differs")
    center = np.asarray(normalization["center"], np.float64)
    radius = normalization["radius"]
    transforms, intrinsics = [], []
    with (np.load(BytesIO(state), allow_pickle=False) as initial,
          open_prepared(descriptor, V4, prepared) as (spec, arrays)):
        check(spec["version"] == 4 and spec["seed"] == 20402 and spec["size"] == list(SIZE) and
              spec["prepared_sha256"] == stream_proof["prepared_sha256"] and
              spec["protocol_sha256"] == proof["protocol_sha256"] and
              spec["views"] == [dict(id=f"train-{i:04d}", role="train") for i in range(255)] and
              np.array_equal(arrays["W2C"], initial["W2C"][:255]) and
              all(np.array_equal(arrays[name], initial[name]) for name in FIELDS),
              "Kitchen v4 training geometry differs from its origin")
        for index, row in enumerate(dev, 255):
            rotation, translation = pose(row["qvec"], row["tvec"])
            w2c = np.eye(4, dtype=np.float32)
            w2c[:3, :3] = rotation
            w2c[:3, 3] = (rotation@center+translation)/radius
            intrinsics.append(raster_intrinsics(row["intrinsics"], row["image_size"], SIZE))
            check(np.array_equal(w2c, initial["W2C"][index]) and
                  np.all(arrays["intrinsics"] == intrinsics[-1]),
                  "Kitchen development pose or 640×480 fixed calibration differs")
            transforms.append(w2c)
    return dict(phase=392, status="PASS", scope="Kitchen development metadata and camera geometry only",
                phase330_readback_sha256=P330, phase331_readback_sha256=P331, phase341_readback_sha256=P341,
                localization_sha256=dev_proof["receipt_sha256"], protocol_sha256=proof["protocol_sha256"],
                descriptor_sha256=V4, prepared_sha256=stream_proof["prepared_sha256"],
                normalized_dev_w2c_sha256=sha256(np.stack(transforms).tobytes()).hexdigest(),
                normalized_dev_intrinsics_sha256=sha256(np.stack(intrinsics).tobytes()).hexdigest(),
                size=list(SIZE), seed=20402, training_views=255, development_views=12,
                final_view_roles=12, training_target_reads=0, development_image_reads=0, final_image_reads=0)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--phase331", type=Path, default=RESULTS/"phase331-kitchen-inputs-20261209-131213")
    cli.add_argument("--localization", type=Path,
                     default=RESULTS/"phase329-kitchen-20261209-210225/development_localization.json")
    cli.add_argument("--descriptor", type=Path,
                     default=RESULTS/"phase376-directional-full-budget-fixture-20261209-180126/descriptor.json")
    cli.add_argument("--prepared", type=Path, default=RESULTS/"phase341-streamed-kitchen-20261209-163521/prepared")
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    write_report(args.out, verify(args.phase331, args.localization, args.descriptor, args.prepared))
    print(digest(args.out))


if __name__ == "__main__":
    main()
