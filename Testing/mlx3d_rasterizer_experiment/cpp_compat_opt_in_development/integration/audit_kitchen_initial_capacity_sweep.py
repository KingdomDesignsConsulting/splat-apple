"""Sweep Kitchen's train-only initialized tile counts without reading any image pixels."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

from phase295_prepare_sh0 import raster_intrinsics, read_map
import prepare_phase341_kitchen_streamed as fixture
from qualification_common import HERE, ROOT, digest, write_report
from run_phase297_replay import check
import run_phase336_prepared_training as parent


PADDED_TARGET = 1_800_000
DENSE_POINTS = 6144
REFERENCE_SIZE = (256, 192)
ANALYZER_SHA = "6ad2849a3658c55bb7fe5cacab6f50303909c45d1a398c40c6892b76c8c6a928"
FIXTURE_SHA = "a7c2514b2cedda32c40a0312749dfaee100caad03455fed6b9a0a06a3a458614"


def array_sha(values):
    return sha256(np.ascontiguousarray(values).tobytes()).hexdigest()


def assess(size, geometry, train):
    raster = dict(geometry, intrinsics=np.array([
        raster_intrinsics(row["intrinsics"], row["image_size"], size) for row in train]))
    with patch.object(fixture, "SIZE", size):
        # Explicit finite checks in the analyzer cover the outputs of the NumPy
        # float32 operations. The local BLAS can also set unrelated FP flags.
        with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
            result = fixture.estimate_initial(raster)
    return dict(size=list(size), **result,
                target_gate=result["max_padded_interactions"] <= PADDED_TARGET and result["depth_spill_views"] == 0)


def extended_input(geometry, train, source, lineage, seed, original_path):
    setup = json.loads(original_path.with_name("receipt.json").read_text())
    root = source.parent / "sparse/0"
    files = {key: digest(root / key) for key in ("cameras.bin", "images.bin", "points3D.bin")}
    protocol_path = Path(os.environ["KITCHEN_PHASE331_INPUTS"]) / "protocol.json"
    protocol = json.loads(protocol_path.read_text())
    check(digest(protocol_path) == lineage["protocol_sha256"] and files == protocol["map_sha256"] == setup["map_sha256"],
          "Training-only sparse map bytes differ")
    names, xyz, rgb, ids, _, single = read_map(root)
    check(single == 0 and set(names) == {row["name"] for row in train}, "Sparse map carries nontraining observations")
    xyz = ((xyz - np.array(setup["center"])) / setup["radius"]).astype(np.float32)
    eligible = np.zeros(len(xyz), dtype=bool)
    for row, camera in zip(train, geometry["W2C"], strict=True):
        intr = raster_intrinsics(row["intrinsics"], row["image_size"], REFERENCE_SIZE)
        with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
            cam = xyz @ camera[:3, :3].T + camera[:3, 3]
        check(np.isfinite(cam).all(), "Nonfinite training-map projection")
        z = np.maximum(cam[:, 2], .01)
        x = intr[0] * cam[:, 0] / z + intr[2]
        y = intr[1] * cam[:, 1] / z + intr[3]
        eligible |= (cam[:, 2] > .1) & (x >= -.5) & (x < REFERENCE_SIZE[0]-.5) & (y >= -.5) & (y < REFERENCE_SIZE[1]-.5)
    candidates = np.flatnonzero(eligible)
    with np.load(original_path, allow_pickle=False) as initialized:
        baseline_ids = initialized["landmark_ids"]
    original = np.sort(np.random.default_rng(seed).choice(candidates, len(baseline_ids), replace=False))
    check(len(candidates) == setup["eligible"] and np.array_equal(ids[original], baseline_ids) and
          np.array_equal(xyz[original], geometry["means"]), "Original eligible set or selected real landmark IDs differ")
    remainder = np.setdiff1d(candidates, original, assume_unique=True)
    check(len(remainder) >= DENSE_POINTS - len(original), "Insufficient additional real training-visible landmarks")
    extra = np.sort(np.random.default_rng(seed).choice(remainder, DENSE_POINTS-len(original), replace=False))
    combined = np.concatenate((original, extra))
    check(len(set(ids[combined])) == DENSE_POINTS, "Duplicate real landmark IDs")
    extra_quaternions = np.zeros((len(extra), 4), dtype=np.float32)
    extra_quaternions[:, 0] = 1
    extended = dict(
        geometry,
        means=np.concatenate((geometry["means"], xyz[extra])),
        scales=np.concatenate((geometry["scales"], np.full((len(extra), 3), -2.9, dtype=np.float32))),
        quaternions=np.concatenate((geometry["quaternions"], extra_quaternions)),
        opacities=np.concatenate((geometry["opacities"], np.full((len(extra), 1), -.25, dtype=np.float32))),
        sh_coeffs=np.concatenate((geometry["sh_coeffs"],
                                 ((np.clip(rgb[extra].astype(np.float32)/255, .02, .98)-.5)/
                                  .28209479177387814)[:, None, :])),
    )
    return extended, dict(train_map_sha256=files, training_observations_capped_to_registered_roles=True,
                          eligible_landmarks=len(candidates), map_landmarks=len(ids), original_points=len(original),
                          added_real_landmarks=len(extra), population=DENSE_POINTS,
                          initial_landmark_ids_sha256=array_sha(ids[combined]), added_landmark_ids_sha256=array_sha(ids[extra]),
                          initializer="retain frozen 4096 in order and append sorted seed-20402 draw of remaining visible landmarks",
                          original_geometry_unchanged=True)


def audit(directory):
    check(digest(HERE / "prepare_phase341_kitchen_streamed.py") == ANALYZER_SHA, "Projected footprint analyzer changed")
    train, _, original, lineage = parent.origin()
    receipt_path = directory / "receipt.json"
    check(digest(receipt_path) == FIXTURE_SHA, "Unexpected Phase 341 fixture receipt")
    fixture_receipt = json.loads(receipt_path.read_text())
    geometry_path = directory / "prepared/geometry.npz"
    geometry_sha = digest(geometry_path)
    check(all(fixture_receipt[key] == value for key, value in lineage.items()) and
          geometry_sha == fixture_receipt["geometry_sha256"] and fixture_receipt["seed"] == parent.SEED,
          "Unexpected prepared geometry or lineage")
    with np.load(geometry_path, allow_pickle=False) as arrays:
        initial = {key: arrays[key] for key in arrays.files}
    source = Path(os.environ["KITCHEN_PHASE329_TRAIN_IMAGES"]).resolve(strict=True)
    check(len(train) == 255 and all(row["role"] == "train" for row in train) and
          digest(source.parent / "receipt.json") == lineage["map_receipt_sha256"], "Training staging differs")
    sizes = [(64*k, 48*k) for k in range(1, 17)]
    sweep = [assess(size, initial, train) for size in sizes]
    passing = [row for row in sweep if row["target_gate"]]
    check(bool(passing), "No tile-aligned 4:3 raster meets the target")
    dense, dense_identity = extended_input(initial, train, source, lineage, fixture_receipt["seed"], original)
    return dict(status="VERIFIED", scope="CPU initial-state footprint only",
                **lineage, fixture_analyzer_sha256=ANALYZER_SHA, fixture_receipt_sha256=FIXTURE_SHA,
                initial_geometry_bundle_sha256=geometry_sha, initial_population=len(initial["means"]),
                initial_geometry_sha256=array_sha(initial["means"]), training_views=len(train), train_image_reads=0,
                dev_reads=0, final_reads=0, physical_gpu_runs=0, padded_interaction_target=PADDED_TARGET,
                absolute_runtime_cap=fixture.INTERACTION_CAP, max_aligned_size=passing[-1]["size"],
                aligned_4x3_sweep=sweep, alternative_6144=dict(**dense_identity, measurements=[
                    assess(size, dense, train) for size in ((336, 252), (640, 480))]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    sys.path.insert(0, str(ROOT))
    check(not os.path.lexists(args.out) and args.out.parent.is_dir(), "Expected new output for the capacity readback")
    write_report(args.out, audit(args.fixture))
    print(digest(args.out))
