"""Prepare the fixed 640×480 Kitchen training stream and estimate initial tile counts on CPU."""

import argparse
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import sys

import numpy as np
from PIL import Image

from phase295_prepare_sh0 import raster_intrinsics
from prepare_phase338_kitchen_capacity import PHASE336_RECEIPT_SHA, PINS, SOURCE_IMAGE_LIMIT, TRAIN_COUNT
from qualification_common import HERE, ROOT, digest, write_report
from run_phase297_replay import check
import run_phase336_prepared_training as parent


SIZE = (640, 480)
SHARD_FRAMES = 16
FRAME_BYTES = SIZE[0] * SIZE[1] * 3
DEPTH_MASK = np.float32(0xFFFFFFFF)
INTERACTION_CAP = 2_000_000
TILE = 16
READBACK_VIEWS = (0, 15, 16, 90, 254)
SOURCE_PINS = {
    **PINS,
    "prepare_phase338_kitchen_capacity.py": "baf0ad9fa4b0c4e142ee6397f1efe5fa6b076a669ead1f871ecf1812ee06407e",
    "../../../../mlx_gs/training/bounded_tiles.py": "591df36095b630837500d5e282ee1aca5caf1f83032e34f26a03167d808db459",
    "../../../../mlx_gs/renderer/projection.py": "493c2a02e25c5089f5648d6b1009cc40db395e38a21c43299361ea21eebf700c",
}


def inputs():
    from mlx_gs import prepared_train
    from mlx_gs.training.practical_checkpoint import FIELDS

    check(all(digest(HERE / name) == expected for name, expected in SOURCE_PINS.items()),
          "Immutable Kitchen preparation or projection source differs")
    check(os.environ["KITCHEN_PHASE336_PREPARED_SHA256"] == PHASE336_RECEIPT_SHA,
          "Expected the verified Phase 336 training-only fixture")
    base_descriptor, base_bundle, base_receipt = parent.prepared()
    base, arrays = prepared_train.load_prepared(base_descriptor, base_receipt["descriptor_sha256"], base_bundle)
    train, sampler, _, lineage = parent.origin()
    check(base["size"] == [256, 192] and base["sampler_order"] == sampler and
          len(train) == TRAIN_COUNT and all(row["role"] == "train" for row in train), "Parent training scope differs")
    check(len(arrays["means"]) == 4096, "Parent starting population differs")

    source = Path(os.environ["KITCHEN_PHASE329_TRAIN_IMAGES"]).resolve(strict=True)
    map_path = source.parent / "receipt.json"
    check(source.name == "train_images" and digest(map_path) == lineage["map_receipt_sha256"],
          "Expected the Phase 329 train-only staging directory")
    receipt = json.loads(map_path.read_text())
    names = [row["name"] for row in train]
    check(len(names) == len(set(names)) == TRAIN_COUNT and receipt["heldout_image_reads"] == 0 and
          receipt["registered_names"] == names and {item.name for item in source.iterdir()} == set(names) and
          {row["name"]: row["sha256"] for row in receipt["training_views"]} ==
          {row["name"]: row["sha256"] for row in train}, "Training-only staging inventory differs")

    rescaled = np.array([raster_intrinsics(row["intrinsics"], row["image_size"], SIZE) for row in train])
    half_pixel = np.array([0.0, 0.0, 0.5, 0.5])
    check(np.allclose(rescaled, (arrays["intrinsics"] + half_pixel) * 2.5 - half_pixel, rtol=0, atol=1e-12),
          "640×480 intrinsics changed ROI or the integer-center convention")
    geometry = {key: arrays[key] for key in (*FIELDS, "W2C")}
    geometry["intrinsics"] = rescaled
    return base, geometry, train, source, lineage


def estimate_initial(geometry):
    """Mirror the immutable float32 footprint and measure padding sensitivity."""
    np32 = np.float32
    means, scales, rotations = (geometry[key] for key in ("means", "scales", "quaternions"))
    check(np.all(scales == scales[:, :1]) and np.array_equal(rotations[0], [1, 0, 0, 0]) and
          np.all(rotations == rotations[0]), "CPU estimate requires the pinned isotropic identity initializer")
    sigma = np.eye(3, dtype=np32) * np.square(np.exp(scales))[:, None, :]
    homogeneous = np.concatenate((means, np.ones((len(means), 1), dtype=np32)), axis=1)
    columns, rows = (SIZE[0] + TILE - 1) // TILE, (SIZE[1] + TILE - 1) // TILE
    visibility_hash = sha256()
    count_rows = []
    for pose, intrinsics in zip(geometry["W2C"], geometry["intrinsics"], strict=True):
        x, y, depth = (pose @ homogeneous.T).T[:, :3].T
        check(np.isfinite(depth).all(), "Nonfinite initial projected depths")
        visible = depth > np32(0.01)
        visibility_hash.update(np.packbits(visible, bitorder="little").tobytes())
        safe_depth = np.where(visible, depth, np32(1))
        fx, fy, cx, cy = intrinsics.astype(np32)
        projected = np.stack((fx * (x / safe_depth) + cx, fy * (y / safe_depth) + cy), axis=1)
        inv = np32(1) / safe_depth
        inv2 = inv * inv
        jacobian = np.zeros((len(means), 2, 3), dtype=np32)
        jacobian[:, 0, 0] = fx * inv
        jacobian[:, 1, 1] = fy * inv
        jacobian[:, 0, 2] = -(fx * x) * inv2
        jacobian[:, 1, 2] = -(fy * y) * inv2
        projection = jacobian @ pose[:3, :3]
        covariance = projection @ sigma @ np.swapaxes(projection, 1, 2) + np.eye(2, dtype=np32) * np32(0.3)
        a, b, c, d = covariance.reshape(-1, 4).T
        mid = np32(0.5) * (a + d)
        determinant = a * d - b * c
        eigen = mid + np.sqrt(np.maximum(np32(1e-10), mid * mid - determinant))
        radius = np.ceil(np32(3) * np.sqrt(np.maximum(np32(1e-10), eigen)))
        radius = np.clip(np.where(visible, radius, np32(0)), 0, 1000)
        check(np.isfinite(projected).all() and np.isfinite(radius).all(), "Nonfinite initial raster footprint")

        def interactions(padding):
            extent = (radius + np32(padding))[:, None]
            lo = np.clip(np.floor((projected - extent) / TILE), 0, [columns - 1, rows - 1]).astype(np.int32)
            hi = np.clip(np.floor((projected + extent) / TILE), 0, [columns - 1, rows - 1]).astype(np.int32)
            output = hi - lo + 1
            return int(np.sum(output[visible, 0] * output[visible, 1], dtype=np.int64))

        lower, upper = np.min(depth), np.max(depth)
        span = upper - lower
        depth_max = np.max(depth[visible]) if np.any(visible) else lower
        quantized_upper = ((depth_max - lower) / (span + np32(1e-6))) * DEPTH_MASK
        count_rows.append((int(visible.sum()), interactions(0), interactions(1), int(radius.max()),
                           float(span), float(quantized_upper)))
    visible_counts, nominal, padded, max_radius, spans, bins = map(np.array, zip(*count_rows, strict=True))
    peak = int(np.argmax(padded))
    return dict(method="float32 frozen projection estimate with a separate 1-pixel padded footprint",
                views=len(count_rows), visible_mask_sha256=visibility_hash.hexdigest(),
                min_visible=int(visible_counts.min()), max_visible=int(visible_counts.max()),
                max_radius_pixels=int(max_radius.max()), min_interactions=int(nominal.min()),
                median_interactions=float(np.median(nominal)), max_interactions=int(nominal.max()),
                max_padded_interactions=int(padded[peak]), max_padded_view=peak,
                interaction_cap=INTERACTION_CAP, padded_headroom=INTERACTION_CAP-int(padded[peak]),
                views_over_cap=int(np.count_nonzero(nominal > INTERACTION_CAP)),
                padded_views_over_cap=int(np.count_nonzero(padded > INTERACTION_CAP)),
                max_depth_span=float(spans.max()), depth_upper_bin=float(bins.max()),
                depth_spill_views=int(np.count_nonzero(bins >= 2**32)),
                initial_gate=bool(np.all(padded <= INTERACTION_CAP) and np.all(bins < 2**32)))


def frame_bytes(source, view):
    from mlx_gs import preview_checkpoint

    content = preview_checkpoint.read_verified(source / view["name"], view["sha256"], SOURCE_IMAGE_LIMIT)
    with Image.open(BytesIO(content)) as image:
        check(list(image.size) == view["image_size"], "Training source raster dimensions differ")
        frame = np.asarray(image.convert("RGB").resize(SIZE, Image.Resampling.LANCZOS))
    check(frame.shape == (SIZE[1], SIZE[0], 3) and frame.dtype == np.uint8, "Target byte layout differs")
    return frame.tobytes(order="C")


def write_targets(directory, train, source):
    hashes = []
    for start in range(0, len(train), SHARD_FRAMES):
        with (directory / f"targets-{start//SHARD_FRAMES:03d}.rgb").open("xb") as shard:
            for view in train[start:start+SHARD_FRAMES]:
                frame = frame_bytes(source, view)
                shard.write(frame)
                hashes.append(sha256(frame).digest())
    with (directory / "target-index.bin").open("xb") as stream:
        stream.write(b"".join(hashes))
    return hashes


def verify_targets(directory, train, source, hashes):
    from mlx_gs import preview_checkpoint

    index = 0
    for start in range(0, len(train), SHARD_FRAMES):
        with (directory / f"targets-{start//SHARD_FRAMES:03d}.rgb").open("rb") as stream:
            for _ in train[start:start+SHARD_FRAMES]:
                wire = stream.read(FRAME_BYTES)
                check(len(wire) == FRAME_BYTES and sha256(wire).digest() == hashes[index], "Packed frame hash differs")
                if index in READBACK_VIEWS:
                    view = train[index]
                    source_bytes = preview_checkpoint.read_verified(source / view["name"], view["sha256"],
                                                                    SOURCE_IMAGE_LIMIT)
                    with Image.open(BytesIO(source_bytes)) as image:
                        expected = image.convert("RGB").resize(SIZE, Image.Resampling.LANCZOS).tobytes()
                    check(wire == expected, "Independent frame conversion differs at sampled view")
                index += 1
            check(not stream.read(1), "Packed shard has trailing bytes")
    return index


def prepare(out):
    check(not os.path.lexists(out) and out.parent.is_dir(), "Expected a new output under an existing directory")
    base, geometry, train, source, lineage = inputs()
    projection = estimate_initial(geometry)
    print(json.dumps(dict(initial_projection=projection)), flush=True)
    out.mkdir()
    directory = out / "prepared"
    directory.mkdir()
    with (directory / "geometry.npz").open("xb") as stream:
        np.savez(stream, **geometry)
    hashes = write_targets(directory, train, source)
    verified = verify_targets(directory, train, source, hashes)
    manifest = dict(version=1, format="rgb8-packed16-v1",
                    geometry_sha256=digest(directory / "geometry.npz"),
                    target_index_sha256=digest(directory / "target-index.bin"))
    manifest_path = directory / "manifest.json"
    with manifest_path.open("xb") as stream:
        stream.write(parent.exact_json(manifest))
    descriptor = dict(base, version=2, size=list(SIZE), prepared_sha256=digest(manifest_path))
    descriptor_path = out / "descriptor.json"
    with descriptor_path.open("xb") as stream:
        stream.write(parent.exact_json(descriptor))
    result = dict(phase=341, status="PASS", size=list(SIZE), seed=base["seed"], **lineage,
                  parent_fixture_receipt_sha256=PHASE336_RECEIPT_SHA, parent_prepared_sha256=base["prepared_sha256"],
                  descriptor_sha256=digest(descriptor_path), prepared_sha256=descriptor["prepared_sha256"], **manifest,
                  train_reads=len(train), development_reads=0, dev_reads=0, final_reads=0,
                  initial_population=len(geometry["means"]), bytes_per_target=FRAME_BYTES,
                  total_target_bytes=FRAME_BYTES*len(train), shard_count=(len(train)+SHARD_FRAMES-1)//SHARD_FRAMES,
                  frames_per_full_shard=SHARD_FRAMES, verified_frames=verified,
                  independent_frame_indices=list(READBACK_VIEWS), initial_projection=projection,
                  sampler_order_sha256=sha256(parent.exact_json(base["sampler_order"])).hexdigest())
    path = out / "receipt.json"
    write_report(path, result)
    print(json.dumps(dict(fixture_receipt_sha256=digest(path), **result), sort_keys=True))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--out", type=Path)
    mode.add_argument("--preflight-only", action="store_true")
    args = parser.parse_args()
    sys.path.insert(0, str(ROOT))
    if args.preflight_only:
        print(json.dumps(estimate_initial(inputs()[1]), sort_keys=True))
    else:
        prepare(args.out)
