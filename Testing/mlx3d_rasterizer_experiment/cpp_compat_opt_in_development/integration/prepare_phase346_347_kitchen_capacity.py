"""Prepare the separately attributed Kitchen raster and initial-population studies."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

import audit_kitchen_initial_capacity_sweep as sweep
from phase295_prepare_sh0 import raster_intrinsics
import prepare_phase341_kitchen_streamed as streamed
from qualification_common import HERE, ROOT, digest, write_report
from run_phase297_replay import check
import run_phase336_prepared_training as parent


SWEEP_PATH = "phase291_320/kitchen_initial_capacity_sweep_readback.json"
SWEEP_SHA = "b300919395bcd1a01a61d665a98a467bd39de522514d1def952431cbea070445"
SWEEP_SCRIPT_SHA = "3a9c2b70d4ea0ffd354a7780fe76141906cd55b88c83530833822dd2b3977ed2"
P338_RECEIPT_SHA = "79be010fd1574a2dc520e8d65b71170ce0a94c458681b166870002c3e5570cb6"
SIZES = {346: (704, 528), 347: (336, 252)}


def read_parent(directory, expected):
    path = directory / "receipt.json"
    check(digest(path) == expected, "Parent fixture receipt SHA differs")
    row = json.loads(path.read_text())
    check(row["status"] == "PASS" and row["dev_reads"] == row["final_reads"] == 0,
          "Parent fixture is outside training-only scope")
    return row


def write_descriptor(out, descriptor):
    path = out / "descriptor.json"
    with path.open("xb") as stream:
        stream.write(parent.exact_json(descriptor))
    return path


def stream_raster(out, geometry, train, source, base, size):
    from mlx_gs.prepared_train_streamed import open_prepared

    directory = out / "prepared"
    directory.mkdir()
    geometry_path = directory / "geometry.npz"
    with geometry_path.open("xb") as stream:
        np.savez(stream, **geometry)
    frame_bytes = size[0] * size[1] * 3
    with patch.object(streamed, "SIZE", size), patch.object(streamed, "FRAME_BYTES", frame_bytes):
        hashes = streamed.write_targets(directory, train, source)
        verified_frames = streamed.verify_targets(directory, train, source, hashes)
    index = directory / "target-index.bin"
    manifest = dict(version=1, format="rgb8-packed16-v1",
                    geometry_sha256=digest(geometry_path), target_index_sha256=digest(index))
    manifest_path = directory / "manifest.json"
    with manifest_path.open("xb") as stream:
        stream.write(parent.exact_json(manifest))
    descriptor = dict(base, size=list(size), prepared_sha256=digest(manifest_path))
    path = write_descriptor(out, descriptor)
    descriptor_sha = digest(path)
    with open_prepared(path, descriptor_sha, directory) as (spec, arrays):
        check(spec == descriptor and all(np.array_equal(arrays[key], geometry[key]) for key in geometry),
              "Streamed CPU validator reports inconsistent geometry")
        arrays["targets"].validate_all()
    shard_sizes = [p.stat().st_size for p in sorted(directory.glob("targets-*.rgb"))]
    full = frame_bytes * streamed.SHARD_FRAMES
    check(shard_sizes == [full] * 15 + [frame_bytes * 15] and verified_frames == len(train),
          "Streamed target bytes or shard sizes differ")
    return dict(descriptor_sha256=descriptor_sha, prepared_sha256=descriptor["prepared_sha256"],
                **manifest, train_reads=len(train), readback_source_decodes=len(streamed.READBACK_VIEWS),
                target_validation="all_views", verified_frames=verified_frames, bytes_per_target=frame_bytes,
                total_target_bytes=sum(shard_sizes), shard_count=len(shard_sizes),
                full_shard_bytes=full, last_shard_bytes=shard_sizes[-1])


def dense_raster(out, geometry, parent338, row338, size, base):
    from mlx_gs.prepared_train import BUNDLE_LIMIT, load_prepared

    old, arrays = load_prepared(parent338 / "descriptor.json", row338["descriptor_sha256"],
                                parent338 / "prepared.npz")
    check(old["version"] == 1 and old["size"] == list(size) and
          all(old[key] == base[key] for key in ("backend", "views", "seed", "sampler_order", "protocol_sha256")) and
          np.array_equal(arrays["W2C"], geometry["W2C"]) and np.array_equal(arrays["intrinsics"], geometry["intrinsics"]),
          "Existing 336×252 training target cohort differs")
    for key in ("means", "scales", "opacities", "sh_coeffs", "quaternions"):
        check(np.array_equal(arrays[key], geometry[key][:len(arrays["means"])]),
              "Alternative population changed an original parameter row")
    pixel_sha = sweep.array_sha(arrays["targets"])
    check(pixel_sha == row338["targets_sha256"], "Parent target byte hash differs")
    bundle = out / "prepared.npz"
    with bundle.open("xb") as stream:
        np.savez(stream, **geometry, targets=arrays["targets"])
    check(bundle.stat().st_size <= BUNDLE_LIMIT, "Nested population exceeded the v1 bundle limit")
    descriptor = dict(old, prepared_sha256=digest(bundle))
    path = write_descriptor(out, descriptor)
    descriptor_sha = digest(path)
    spec, loaded = load_prepared(path, descriptor_sha, bundle)
    check(spec == descriptor and sweep.array_sha(loaded["targets"]) == pixel_sha and
          all(np.array_equal(loaded[key], geometry[key]) for key in geometry), "Packed dense CPU validation differs")
    return dict(descriptor_sha256=descriptor_sha, prepared_sha256=descriptor["prepared_sha256"],
                train_reads=0, copied_prepared_targets=len(old["views"]), target_validation="all_views",
                targets_sha256=pixel_sha, prepared_bytes=bundle.stat().st_size, v1_bundle_limit=BUNDLE_LIMIT,
                v1_bundle_headroom=BUNDLE_LIMIT - bundle.stat().st_size, parent_target_receipt_sha256=P338_RECEIPT_SHA)


def prepare(args):
    size = SIZES[args.phase]
    check(not os.path.lexists(args.out) and args.out.parent.is_dir(), "Output must be new and have an existing parent")
    check(digest(HERE / SWEEP_PATH) == SWEEP_SHA and digest(HERE / "audit_kitchen_initial_capacity_sweep.py") ==
          SWEEP_SCRIPT_SHA and digest(HERE / "prepare_phase341_kitchen_streamed.py") == sweep.ANALYZER_SHA,
          "Pinned capacity sweep or streamed source differs")
    evidence = json.loads((HERE / SWEEP_PATH).read_text())
    row341 = read_parent(args.phase341, sweep.FIXTURE_SHA)
    base_path = args.phase341 / "descriptor.json"
    geometry_path = args.phase341 / "prepared/geometry.npz"
    check(digest(base_path) == row341["descriptor_sha256"] and digest(geometry_path) == row341["geometry_sha256"],
          "Verified 640×480 parent descriptor or geometry differs")
    base = json.loads(base_path.read_text())
    train, sampler, original, lineage = parent.origin()
    check(base["version"] == 2 and base["sampler_order"] == sampler and len(train) == 255 and
          all(node["role"] == "train" for node in train) and
          all(evidence[key] == row341[key] == value for key, value in lineage.items()),
          "Training-only cohort or lineage differs")
    source = Path(os.environ["KITCHEN_PHASE329_TRAIN_IMAGES"]).resolve(strict=True)
    map_path = source.parent / "receipt.json"
    check(source.name == "train_images" and digest(map_path) == lineage["map_receipt_sha256"],
          "Expected the original stage of verified training photos")
    names = [node["name"] for node in train]
    check(set(names) == {path.name for path in source.iterdir()}, "Training photo inventory differs")
    with np.load(geometry_path, allow_pickle=False) as arrays:
        geometry = {key: arrays[key] for key in arrays.files}
    contribution = {}
    if args.phase == 346:
        expected, = [entry for entry in evidence["aligned_4x3_sweep"] if entry["size"] == list(size)]
        check(evidence["max_aligned_size"] == list(size), "Higher raster is not the maximum approved aligned size")
    else:
        geometry, contribution = sweep.extended_input(geometry, train, source, lineage, base["seed"], original)
        nested = evidence["alternative_6144"]
        check(all(nested[key] == value for key, value in contribution.items()), "Nested real landmark identity differs")
        expected, = [entry for entry in nested["measurements"] if entry["size"] == list(size)]
    geometry["intrinsics"] = np.array([raster_intrinsics(row["intrinsics"], row["image_size"], size) for row in train])
    projection = sweep.assess(size, geometry, train)
    check(projection == expected and projection["target_gate"], "Rebuilt initial footprint failed its frozen CPU gate")
    args.out.mkdir()
    if args.phase == 346:
        product = stream_raster(args.out, geometry, train, source, base, size)
    else:
        row338 = read_parent(args.phase338, P338_RECEIPT_SHA)
        product = dense_raster(args.out, geometry, args.phase338, row338, size, base)
    result = dict(status="PASS", phase=args.phase, size=list(size), initial_population=len(geometry["means"]),
                  seed=base["seed"], cpu_sweep_sha256=SWEEP_SHA, parent_phase341_fixture_sha256=sweep.FIXTURE_SHA,
                  sampler_order_sha256=sha256(parent.exact_json(sampler)).hexdigest(), training_views=len(train),
                  dev_reads=0, final_reads=0, initial_projection=projection, **lineage, **contribution, **product)
    path = args.out / "receipt.json"
    write_report(path, result)
    print(json.dumps(dict(fixture_receipt_sha256=digest(path), **result), sort_keys=True))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", required=True, choices=tuple(SIZES), type=int)
    parser.add_argument("--phase341", required=True, type=Path)
    parser.add_argument("--phase338", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    if args.phase == 347 and args.phase338 is None:
        parser.error("Phase 347 requires the authenticated Phase 338 target fixture")
    sys.path.insert(0, str(ROOT))
    prepare(args)
