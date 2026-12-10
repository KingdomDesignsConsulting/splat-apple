"""Verify the packed Room training order and map without opening any source photographs."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import struct

import numpy as np

DOC = Path(__file__).resolve().parent
SIZE = (384, 256)
COUNTS = {"dev": 15, "final": 41, "train": 255}


def check(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def map_cameras(folder):
    """Read the original PINHOLE raster and registered camera poses only."""
    camera_struct = struct.Struct("<QiiQQ4d")
    count, camera, model, width, height, fx, fy, cx, cy = camera_struct.unpack((folder / "cameras.bin").read_bytes())
    check(count == model == 1 and (width, height) == (1557, 1038), "Unexpected Room pinhole camera")
    factor_x, factor_y = SIZE[0] / width, SIZE[1] / height
    intrinsics = np.array([fx * factor_x, fy * factor_y, cx * factor_x - .5, cy * factor_y - .5])
    poses = {}
    struct_image = struct.Struct("<i7di")
    with (folder / "images.bin").open("rb") as stream:
        n, = struct.unpack("<Q", stream.read(8))
        for _ in range(n):
            _, w, x, y, z, tx, ty, tz, camera_id = struct_image.unpack(stream.read(struct_image.size))
            name = bytearray()
            while len(name) < 512:
                char = stream.read(1)
                if char == b"\0":
                    break
                check(len(char) == 1, "Truncated COLMAP image name")
                name.extend(char)
            else:
                raise ValueError("Unterminated COLMAP image name")
            image = name.decode("ascii")
            check(camera_id == camera and image not in poses, "Wrong camera or repeated registered image")
            vector = np.array([x, y, z])
            skew = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
            rotation = (w * w - vector @ vector) * np.eye(3) + 2 * np.outer(vector, vector) + 2 * w * skew
            poses[image] = rotation, np.array([tx, ty, tz])
            points, = struct.unpack("<Q", stream.read(8))
            stream.seek(points * 24, 1)
        check(not stream.read(1), "Trailing COLMAP image bytes")
    return intrinsics, poses


def audit(fixture, map_run, authored_path):
    evidence_path = DOC / "phase326_first_map_independent_readback.json"
    split_path = DOC / "phase325_room_metadata_split.json"
    provenance = read(evidence_path)
    split = read(split_path)
    proof = read(authored_path)
    source_path, protocol_path = fixture / "source.json", fixture / "protocol.json"
    root = fixture / "packed"
    storage = root / "prepared"
    source, protocol = read(source_path), read(protocol_path)
    descriptor, receipt = read(root / "descriptor.json"), read(root / "receipt.json")
    manifest = read(storage / "manifest.json")
    map_path = map_run / "sparse/0"
    budgets = provenance["count_contract"]
    role = Counter(row["role"] for row in split["views"])
    split_train = {row["name"] for row in split["views"] if row["role"] == "train"}
    omit = {row["name"] for row in provenance["missing_training_views"]}
    ordered = sorted(split_train - omit)
    staged = {row["name"]: row["sha256"] for row in read(map_run / "staged.json")["training_views"]}
    actual_map = {name: digest(map_path / name) for name in provenance["original_map_sha256"]}
    check(role == COUNTS and len(split_train) == len(staged) == budgets["expected"] == 255 and
          split_train == staged.keys() and len(omit) == 4 and len(ordered) == budgets["selected_registered"] == 251 and
          actual_map == provenance["original_map_sha256"] == protocol["map_file_sha256"] == proof["map_provenance"] and
          digest(split_path) == provenance["phase325_manifest_sha256"] == protocol["split_sha256"] and
          digest(evidence_path) == protocol["map_evidence_sha256"] == proof["map_evidence_sha256"] and
          digest(map_run / "staged.json") == protocol["map_staging_sha256"] == proof["raw_staged_manifest_sha256"] and
          digest(map_run / "failure.json") == provenance["original_failure_sha256"] and
          read(map_run / "failure.json")["stage"] == "map validation" and
          provenance["status"] == protocol["original_map_status"] == "INCOMPLETE" and
          proof["original_room_quality_gate"] == "INCOMPLETE_251_OF_255" and
          set(protocol["excluded_missing_roles"]) == omit and
          (protocol["excluded_development"], protocol["excluded_final"]) == (15, 41),
          "Historical Room split, 251-only map or unclosed quality gate differs")
    ids = [f"train-{n:04d}" for n in range(len(ordered))]
    check(protocol["ordered_training_source"] == [dict(id=i, role="train", file=n, sha256=staged[n])
                                                   for i, n in zip(ids, ordered, strict=True)] and
          descriptor["views"] == [dict(id=i, role="train") for i in ids],
          "Ordered packed dataset provenance differs from registered training roles")

    digest_descriptor = digest(root / "descriptor.json")
    digest_protocol = digest(protocol_path)
    digest_manifest = digest(storage / "manifest.json")
    sampler = descriptor["sampler_order"]
    sampler_data = json.dumps(sampler, separators=(",", ":")).encode() + b"\n"
    check(source["sampler_order"] == sampler == np.random.default_rng(20402).permutation(251).tolist() and
          sha256(sampler_data).hexdigest() == protocol["sampler_sha256"] == proof["ordered_training_sampler_sha256"] and
          descriptor["size"] == source["size"] == list(SIZE) and
          descriptor["seed"] == source["seed"] == protocol["seed"] == 20402 and
          descriptor["version"] == 3 and descriptor["backend"] == "deterministic-sh0-keyfix-v2" and
          digest_descriptor == receipt["descriptor_sha256"] == proof["corrected_descriptor_sha256"] and
          digest_protocol == descriptor["protocol_sha256"] == receipt["protocol_sha256"] ==
          source["protocol_sha256"] == proof["protocol_sha256"] and
          digest_manifest == descriptor["prepared_sha256"] == receipt["prepared_sha256"] ==
          proof["storage_manifest_sha256"] and
          digest(source_path) == receipt["source_manifest_sha256"] == proof["source_manifest_sha256"] and
          digest(root / "receipt.json") == proof["authored_receipt_sha256"] and
          receipt["checkpoint_identity"] == descriptor["backend"] + ":" + digest_descriptor and
          manifest["format"] == "rgb8-packed16-v1" and manifest["version"] == 1,
          "Packed descriptor, protocol or checkpoint identity bindings differ")

    intrinsics, registered = map_cameras(map_path)
    check(set(registered) == set(ordered), "Actual registered camera set differs")
    poses = [registered[name] for name in ordered]
    centers = np.array([-r.T @ t for r, t in poses])
    mean = np.mean(centers, axis=0)
    radius = np.linalg.norm(centers - mean, axis=1).max()
    w2c = np.tile(np.eye(4, dtype=np.float64), (251, 1, 1))
    for matrix, (rotation, translation) in zip(w2c, poses, strict=True):
        matrix[:3, :3] = rotation
        matrix[:3, 3] = (rotation @ mean + translation) / radius
    geometry = storage / "geometry.npz"
    check(digest(geometry) == manifest["geometry_sha256"] == source["geometry"]["sha256"] ==
          receipt["geometry_sha256"] == proof["geometry_sha256"], "Packed normalized geometry differs")
    with np.load(geometry, allow_pickle=False) as arrays:
        delta = np.max(np.abs(arrays["W2C"] - w2c))
        check(delta < 1e-7 and np.max(np.abs(arrays["intrinsics"] - intrinsics)) < 1e-10 and
              np.allclose(mean, protocol["normalized_geometry"]["center"], atol=1e-12, rtol=0) and
              abs(radius - protocol["normalized_geometry"]["radius"]) < 1e-12 and
              arrays["means"].shape == (4096, 3), "Normalized fixture geometry differs from independently read poses")

    target_index = storage / "target-index.bin"
    expected_index = b"".join(bytes.fromhex(row["sha256"]) for row in source["views"])
    check(digest(target_index) == manifest["target_index_sha256"] == receipt["target_index_sha256"] ==
          proof["target_index_sha256"] and target_index.read_bytes() == expected_index and
          [(r["id"], r["role"], r["encoding"], r["file"]) for r in source["views"]] ==
          [(i, "train", "rgb8", f"{i}.rgb") for i in ids],
          "Unexpected authenticated target inventory")
    size = SIZE[0] * SIZE[1] * 3
    shards = {}
    for low in range(0, len(ids), 16):
        path = storage / f"targets-{low // 16:03}.rgb"
        checksum = sha256()
        with path.open("rb") as stream:
            for index in range(low, min(low + 16, len(ids))):
                rgb = stream.read(size)
                check(len(rgb) == size and sha256(rgb).digest() == expected_index[index * 32:(index + 1) * 32],
                      "Packed RGB view digest differs")
                checksum.update(rgb)
            check(not stream.read(1), "Extra bytes in a packed target shard")
        shards[path.name] = checksum.hexdigest()
    check(shards == proof["ordered_shard_sha256"] and len(shards) == receipt["target_shards"] == 16 and
          len(ids) * size == receipt["target_bytes"] == proof["target_bytes"] and
          proof["cpu_validation"]["status"] == "PASS" and proof["cpu_validation"]["target_validation"] == "all_views" and
          proof["cpu_validation"]["training_views"] == len(ids) and
          proof["cpu_validation"]["identity"] == receipt["checkpoint_identity"],
          "CPU proof does not bind the complete registered Room fixture")
    return dict(phase=358, status="VERIFIED", original_quality_gate="INCOMPLETE_251_OF_255",
                omitted_training_roles=len(omit), untouched_development_roles=role["dev"], untouched_final_roles=role["final"],
                authored_readback_sha256=digest(authored_path), normalized_camera_max_absolute_error=float(delta),
                independently_verified_training_frames=len(ids), target_bytes=len(ids) * size, shards=len(shards),
                authored_receipt_sha256=digest(root / "receipt.json"), source_manifest_sha256=digest(source_path),
                descriptor_sha256=digest_descriptor, protocol_sha256=digest_protocol,
                geometry_sha256=digest(geometry), storage_sha256=digest_manifest, source_photo_reads=0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("fixture", "map-run", "authored", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.fixture, args.map_run, args.authored)
    with args.out.open("x") as report:
        json.dump(result, report, sort_keys=True, indent=2, allow_nan=False)
        report.write("\n")
