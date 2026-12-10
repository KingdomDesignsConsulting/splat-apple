"""Check the higher-resolution prepared fixture without loading source image files or MLX."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np


FIELDS = ("means", "scales", "quaternions", "opacities", "sh_coeffs")
P336_SHA = "3cfb7394d3906b1dca53e8bab69acb919c92281cdea48ef1af75fd00d21bb127"
CAP_BYTES = 64 * 2**20


def require(valid, message):
    if not valid:
        raise ValueError(message)


def digest(path):
    with path.open("rb") as stream:
        checksum = sha256()
        for chunk in iter(lambda: stream.read(2**20), b""):
            checksum.update(chunk)
        return checksum.hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def array_sha(array):
    return sha256(array.tobytes(order="C")).hexdigest()


def depth_audit(means, poses):
    home = np.column_stack((means, np.ones(len(means), dtype=np.float32)))
    spans, ratios, points_visible = [], [], []
    for matrix in poses:
        z = (matrix @ home.T).T[:, 2]
        require(z.dtype == np.float32 and np.isfinite(z).all(), "Nonfinite projected fixture depth")
        visible = z > np.float32(.01)
        depth_span = z.max() - z.min()
        spans.append(float(depth_span))
        points_visible.append(int(visible.sum()))
        if visible.any():
            maximum = z[visible].max()
            ratio = (maximum - z.min()) / (depth_span + np.float32(1e-6))
            packed_depth = np.float32(ratio * np.float32(0xffffffff))
            require(0 <= float(packed_depth) < 2**32, "Legacy tile-bin overflow in a training camera")
            ratios.append(float(packed_depth) / 2**32)
    require(len(spans) == len(ratios) == 255, "A prepared training camera has no visible population")
    return dict(cameras_with_checked_bins=len(ratios), overflow_cameras=0, minimum_depth_span=min(spans),
                maximum_depth_span=max(spans), maximum_depth_bin_fraction=max(ratios),
                minimum_visible_points=min(points_visible), maximum_visible_points=max(points_visible))


def audit(old, new):
    prior_receipt = old / "receipt.json"
    next_receipt = new / "receipt.json"
    before, after = read(prior_receipt), read(next_receipt)
    before_spec = read(old / "descriptor.json")
    after_spec = read(new / "descriptor.json")
    require(digest(prior_receipt) == P336_SHA == after["parent_fixture_receipt_sha256"],
            "Phase 336 input identity differs")
    for directory, receipt, descriptor, phase in ((old, before, before_spec, 336), (new, after, after_spec, 338)):
        require(receipt["status"] == "PASS" and receipt["phase"] == phase and receipt["train_reads"] == 255
                and receipt["dev_reads"] == receipt["final_reads"] == 0
                and descriptor["views"] == [dict(id=f"train-{i:04d}", role="train") for i in range(255)]
                and digest(directory / "descriptor.json") == receipt["descriptor_sha256"]
                and digest(directory / "prepared.npz") == receipt["prepared_sha256"] == descriptor["prepared_sha256"],
                "Prepared receipt or cohort differs")
    require(before_spec["size"] == [256, 192] and after_spec["size"] == [336, 252] and
            after_spec == {**before_spec, "size": [336, 252], "prepared_sha256": after["prepared_sha256"]}
            and after["parent_prepared_sha256"] == before["prepared_sha256"] and
            sorted(after_spec["sampler_order"]) == list(range(255)) and
            after["seed"] == before["seed"] == 20402 and after["pixel_ratio"] == 1.72265625,
            "Resolution change also altered the frozen sampler or descriptor")
    require(all(after[key] == before[key] for key in (
        "phase331_report_sha256", "phase331_inputset_sha256", "map_receipt_sha256",
        "original_prepared_sha256", "original_worker_sha256", "protocol_sha256")),
            "Parent training lineage differs")
    with (np.load(old / "prepared.npz", allow_pickle=False) as prior,
          np.load(new / "prepared.npz", allow_pickle=False) as expanded):
        members = set((*FIELDS, "W2C", "intrinsics", "targets"))
        require(set(prior.files) == set(expanded.files) == members and
                all(array_sha(prior[key]) == array_sha(expanded[key]) for key in (*FIELDS, "W2C")),
                "Point initialization or camera poses changed")
        poses, means = expanded["W2C"], expanded["means"]
        first_k, second_k, target = prior["intrinsics"], expanded["intrinsics"], expanded["targets"]
        require(poses.shape == (255, 4, 4) and poses.dtype == means.dtype == np.float32
                and means.shape == (4096, 3) and first_k.shape == second_k.shape == (255, 4) and
                first_k.dtype == second_k.dtype == np.float64, "Prepared numeric layout differs")
        offset = np.array([0., 0., .5, .5])
        expected = (first_k + offset) * (21 / 16) - offset
        residual = float(np.max(np.abs(expected - second_k)))
        require(residual <= 1e-12 and array_sha(poses) == after["w2c_sha256"]
                and array_sha(second_k) == after["intrinsics_sha256"], "Principal-point conversion differs")
        require(target.shape == (255, 252, 336, 3) and target.dtype == np.uint8
                and target.nbytes == after["target_bytes"] and array_sha(target) == after["targets_sha256"],
                "Higher-resolution stored target payload differs")
        depth = depth_audit(means, poses)
    size = (new / "prepared.npz").stat().st_size
    require(size == after["prepared_bytes"] <= CAP_BYTES, "Expanded bundle exceeds the v1 byte budget")
    return dict(status="VERIFIED", phase=338, scope="CPU prepared fixture", receipt_sha256=digest(next_receipt),
                descriptor_sha256=after["descriptor_sha256"], prepared_sha256=after["prepared_sha256"],
                parent_fixture_receipt_sha256=P336_SHA, prepared_bytes=size, max_bytes=CAP_BYTES,
                spare_bytes=CAP_BYTES - size, resolution=after_spec["size"], training_views=255,
                fixture_train_pixel_reads=255, fixture_dev_pixel_reads=0, fixture_final_pixel_reads=0,
                audit_source_image_reads=0, identical_initial_population=4096, exact_camera_poses=True,
                exact_sampler=True, principal_point_residual=residual, depth=depth)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("parent-fixture", "fixture", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.parent_fixture, args.fixture)
    with args.out.open("x") as stream:
        json.dump(result, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
