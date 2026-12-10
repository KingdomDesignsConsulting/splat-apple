"""Repack the authenticated Phase 341 fixture with the ordinary CPU CLI."""
import argparse
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np

ROOT = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(ROOT))

from mlx_gs.prepared_train_streamed import regular_file
from mlx_gs.preview_checkpoint import read_verified, unique_object

PHASE341_READBACK = "d96f7d282d86cd1a1a84a718cdf0a6c3ebeafb78b116a25c434497de549434ac"
PHASE345_DESCRIPTOR = "5dc50b6827fbea825dc6cff9c778f6ba7e483ca6311f6106780c66f9b3a10dcb"
PHASE345_STEP119 = "bfa5f39475c0f0f8a66dbf19974ed28f62d9a047e1b2c73edc54c5d3136c27a4"
BACKEND = "deterministic-sh0-keyfix-v2"


def require(passes, message):
    if not passes:
        raise ValueError(message)


def canonical(data):
    return (json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode()


def read_json(payload):
    return json.loads(payload, object_pairs_hook=unique_object)


def sharding(storage, index, frame_bytes, views, per_shard, source=None):
    """Check every exact frame digest and record complete shard digests in order."""
    names = {"geometry.npz", "manifest.json", "target-index.bin"}
    shard_checks = {}
    directory = os.open(storage, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        for start in range(0, len(views), per_shard):
            name = f"targets-{start // per_shard:03d}.rgb"
            names.add(name)
            digest = sha256()
            end = min(start + per_shard, len(views))
            with regular_file(directory, name) as (stream, size):
                require(size == (end - start) * frame_bytes, f"Wrong shard length: {name}")
                for row in range(start, end):
                    payload = stream.read(frame_bytes)
                    require(len(payload) == frame_bytes and sha256(payload).digest() == index[row * 32:(row + 1) * 32],
                            f"Frame differs at slot {row}")
                    digest.update(payload)
                    if source is not None:
                        (source / f"target-{row:03d}.rgb").write_bytes(payload)
            shard_checks[name] = digest.hexdigest()
        require(set(os.listdir(directory)) == names, "Unexpected storage members")
    finally:
        os.close(directory)
    return shard_checks


def cli(module, *args):
    command = [sys.executable, "-E", "-m", module, *map(str, args)]
    child = subprocess.run(command, cwd=ROOT, capture_output=True, check=False, timeout=120)
    if child.returncode:
        raise RuntimeError(f"{module} failed ({child.returncode}): {child.stderr.decode().strip()}")
    return read_json(child.stdout)


def authenticate(fixture):
    ledger = Path(__file__).with_name("phase341_streamed_fixture_readback.json")
    parent = read_json(read_verified(ledger, PHASE341_READBACK, 16_384))
    receipt = read_json(read_verified(fixture / "receipt.json", parent["fixture_receipt_sha256"], 16_384))
    descriptor = read_json(read_verified(fixture / "descriptor.json", parent["descriptor_sha256"], 32_768))
    storage = fixture / "prepared"
    spec = read_json(read_verified(storage / "manifest.json", parent["prepared_sha256"], 16_384))
    for field in ("prepared_sha256", "protocol_sha256", "size", "seed"):
        require(receipt[field] == descriptor[field] == parent[field], f"Historical receipt differs: {field}")
    require(receipt["status"] == "PASS" and receipt["phase"] == 341 and descriptor["version"] == 2,
            "Historical input version differs")
    views = descriptor["views"]
    n = len(views)
    shape = descriptor["size"]
    require(n == parent["train_reads"] == parent["verified_frames"] == 255 and shape == [640, 480] and
            all(v["role"] == "train" for v in views) and receipt["development_reads"] == receipt["final_reads"] == 0,
            "Unexpected frozen training scope")
    order = descriptor["sampler_order"]
    require(sorted(order) == list(range(n)) and sha256(canonical(order)).hexdigest() == parent["sampler_order_sha256"],
            "Unexpected sampler order")
    require(spec == dict(version=1, format=parent["format"], geometry_sha256=parent["geometry_sha256"],
                         target_index_sha256=parent["target_index_sha256"]), "Frozen storage manifest differs")
    return parent, descriptor


def run(fixture, checkpoint, private):
    parent, descriptor = authenticate(fixture)
    storage = fixture / "prepared"
    geometry_sha = parent["geometry_sha256"]
    index_sha = parent["target_index_sha256"]
    views = descriptor["views"]
    geometry = read_verified(storage / "geometry.npz", geometry_sha, 64 * 2**20)
    index = read_verified(storage / "target-index.bin", index_sha, 32 * len(views))
    frame_bytes, per_shard = (parent[key] for key in ("bytes_per_target", "frames_per_full_shard"))
    require(len(index) == 32 * len(views) and frame_bytes == 640 * 480 * 3, "Unexpected frame index or dimensions")
    private.mkdir(mode=0o700)
    packed = private / "packed"
    source_manifest_path = private / "source.json"
    with TemporaryDirectory(prefix="sources-", dir=private) as folder:
        source = Path(folder)
        (source / "geometry.npz").write_bytes(geometry)
        shards = sharding(storage, index, frame_bytes, views, per_shard, source=source)
        manifest = dict(version=1, size=descriptor["size"], seed=descriptor["seed"],
                        protocol_sha256=descriptor["protocol_sha256"], sampler_order=descriptor["sampler_order"],
                        geometry=dict(file="geometry.npz", sha256=geometry_sha), views=[
                            dict(id=view["id"], role=view["role"], encoding="rgb8", file=f"target-{i:03d}.rgb",
                                 sha256=index[32*i:32*(i+1)].hex()) for i, view in enumerate(views)])
        payload = canonical(manifest)
        source_manifest_path.write_bytes(payload)
        source_sha = sha256(payload).hexdigest()
        receipt = cli("mlx_gs.pack_prepared_streamed", "--source-dir", source, "--source-manifest", source_manifest_path,
                      "--source-manifest-sha256", source_sha, "--backend", BACKEND, "--out", packed)
    output = packed / "prepared"
    published = (packed / "receipt.json").read_bytes()
    new_descriptor = packed / "descriptor.json"
    expected_identity = f"{BACKEND}:{PHASE345_DESCRIPTOR}"
    require(receipt == read_json(published) and receipt["status"] == "PASS" and
            receipt["source_manifest_sha256"] == source_sha and receipt["source_encodings"] == ["rgb8"] and
            receipt["descriptor_version"] == 3 and receipt["descriptor_sha256"] == PHASE345_DESCRIPTOR and
            receipt["checkpoint_identity"] == expected_identity and receipt["prepared_sha256"] == parent["prepared_sha256"] and
            receipt["geometry_sha256"] == geometry_sha and receipt["target_index_sha256"] == index_sha and
            receipt["training_views"] == len(views) and receipt["target_bytes"] == parent["total_target_bytes"] and
            receipt["target_shards"] == parent["shard_count"] and receipt["population"] == parent["initial_population"],
            "New ordinary-CLI receipt differs")
    require(read_json(read_verified(new_descriptor, PHASE345_DESCRIPTOR, 32_768)) ==
            dict(descriptor, version=3, backend=BACKEND), "Corrected descriptor fields differ")
    read_verified(output / "manifest.json", parent["prepared_sha256"], 16_384)
    packed_geometry = read_verified(output / "geometry.npz", geometry_sha, 64 * 2**20)
    packed_index = read_verified(output / "target-index.bin", index_sha, 32 * len(views))
    require(index == packed_index and geometry == packed_geometry and
            sharding(output, packed_index, frame_bytes, views, per_shard) == shards,
            "Repacked storage bytes differ")
    tensors = {}
    with (np.load(BytesIO(geometry), allow_pickle=False) as original,
          np.load(BytesIO(packed_geometry), allow_pickle=False) as repacked):
        require(set(original.files) == set(repacked.files) ==
                {"means", "scales", "quaternions", "opacities", "sh_coeffs", "W2C", "intrinsics"},
                "Unexpected geometry member names")
        for field in sorted(original.files):
            before, after = original[field], repacked[field]
            require(before.shape == after.shape and before.dtype == after.dtype and
                    before.tobytes() == after.tobytes(), f"Geometry tensor differs: {field}")
            tensors[field] = dict(shape=list(after.shape), dtype=after.dtype.str, sha256=sha256(after.tobytes()).hexdigest())
    validation = cli("mlx_gs.prepared_train_streamed", "--descriptor", new_descriptor, "--descriptor-sha256",
                     PHASE345_DESCRIPTOR, "--prepared", output, "--resume", checkpoint, "--resume-sha256",
                     PHASE345_STEP119, "--validate-only")
    require(validation["status"] == "PASS" and validation["mode"] == "validation" and
            validation["backend"] == BACKEND and validation["version"] == 3 and
            validation["identity"] == expected_identity and validation["training_descriptor_sha256"] == PHASE345_DESCRIPTOR and
            validation["resume_sha256"] == PHASE345_STEP119 and validation["start_step"] == 119 and
            validation["target_validation"] == "all_views" and validation["training_views"] == len(views),
            "Existing corrected checkpoint validation differs")
    return dict(version=1, phase=357, status="PASS", descriptor_sha256=PHASE345_DESCRIPTOR,
                p341_readback_sha256=PHASE341_READBACK, p341_receipt_sha256=parent["fixture_receipt_sha256"],
                original_descriptor_sha256=parent["descriptor_sha256"], source_manifest_sha256=source_sha,
                portably_packed_receipt_sha256=sha256(published).hexdigest(),
                packer_source_sha256=sha256((ROOT / "mlx_gs/pack_prepared_streamed.py").read_bytes()).hexdigest(),
                validation=validation, sampler_sha256=parent["sampler_order_sha256"],
                ordered_view_records_sha256=sha256(canonical(views)).hexdigest(), geometry_arrays=tensors,
                geometry_sha256=geometry_sha, ordered_target_index_sha256=index_sha, ordered_shard_sha256=shards,
                bytes_per_frame=frame_bytes, frames_verified=len(views), target_bytes=receipt["target_bytes"],
                size=receipt["size"], population=receipt["population"], source_photo_reads=0, development_reads=0,
                final_reads=0, training_updates=0, comparison="Exact RGB, geometry, sampler, storage and corrected identity")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase341-fixture", type=Path, required=True)
    parser.add_argument("--phase345-checkpoint", type=Path, required=True)
    parser.add_argument("--private-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = run(args.phase341_fixture.resolve(strict=True), args.phase345_checkpoint.resolve(strict=True),
                 args.private_dir.resolve())
    with args.out.open("x") as stream:
        json.dump(report, stream, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")
