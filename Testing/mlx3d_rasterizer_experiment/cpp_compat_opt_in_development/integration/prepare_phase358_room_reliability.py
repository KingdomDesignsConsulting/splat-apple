"""Prepare the 251 registered Room training roles for a standalone workflow test."""
import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
from PIL import Image

from phase295_prepare_sh0 import raster_intrinsics, read_map, require
import prepare_phase341_kitchen_streamed as initial
from qualification_common import HERE, ROOT, digest

sys.path.insert(0, str(ROOT))
from mlx_gs.preview_checkpoint import read_verified, unique_object
from mlx_gs.training.keyfix_identity import BACKEND

SIZE = (384, 256)
ORIGINAL = (1557, 1038)
SEED = 20402
INITIAL_POINTS = 4096
COUNT = 251
FRAME_BYTES = SIZE[0] * SIZE[1] * 3
EVIDENCE_SHA = "410abecf070bbd1516e9ea970cf29b181fd13b67e386dcc6c7c9af3c1dc15fd1"
STAGED_SHA = "72318c15909fc5566ab98ef8f731f6652456cdb87b5351d7d918d01070395d1c"
MAP_PROTOCOL_SHA = "57ebddeca3cc506daa172045ffcba999f5fe0d2558c2526773e7976fc4b9bf6f"
POSE_SHA = "532c893c9b9d4b97df4da4d1a1354d55be4d516c78c06efbf91bd82c4fa0f02e"
INTRINSICS_SHA = "93c37a8dfe635606b7a77f5033e4fabc750db28e0a36179d37869715be932f01"
POINT_IDS_SHA = "aa5ef47ec6238cf17ed74258cdc8774606a2f1b2856681d3c5404db395634a69"
SAMPLER_SHA = "1ffc1a118e978e6964ab6903a838c5b21a088114beaf1a02b52f60a68f570272"


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode() + b"\n"


def record(path, identity):
    return json.loads(read_verified(path, identity, 2**20), object_pairs_hook=unique_object)


def save(path, value):
    data = canonical(value)
    with path.open("xb") as stream:
        stream.write(data)
    return sha256(data).hexdigest()


def cli(module, *args):
    cmd = [sys.executable, "-E", "-m", module, *map(str, args)]
    child = subprocess.run(cmd, cwd=ROOT, capture_output=True, check=True, timeout=120)
    return json.loads(child.stdout, object_pairs_hook=unique_object)


def inputs(map_run):
    documents = HERE / "phase291_320"
    evidence = record(documents / "phase326_first_map_independent_readback.json", EVIDENCE_SHA)
    roles = record(documents / "phase325_room_metadata_split.json", evidence["phase325_manifest_sha256"])
    staged = record(map_run / "staged.json", STAGED_SHA)
    rejected = record(map_run / "failure.json", evidence["original_failure_sha256"])
    protocol = record(map_run / "protocol.json", MAP_PROTOCOL_SHA)
    require(evidence["status"] == "INCOMPLETE" and rejected["stage"] == "map validation" and
            protocol["phase325_manifest_sha256"] == evidence["phase325_manifest_sha256"] and
            protocol["source_map_reads"] == 0 and protocol["source_pose_seed"] is False,
            "Incorrect immutable Room mapping evidence")
    train = {row["name"] for row in roles["views"] if row["role"] == "train"}
    omit = {item["name"] for item in evidence["missing_training_views"]}
    image_sha = {r["name"]: r["sha256"] for r in staged["training_views"]}
    sparse = map_run / "sparse/0"
    map_sha = evidence["original_map_sha256"]
    require(len(train) == len(image_sha) == 255 and train == image_sha.keys() and len(omit) == 4 and omit <= train and
            all(digest(sparse / name) == value for name, value in map_sha.items()), "Incorrect map or image inventory")
    model, points, colors, ids, repeats, singles = read_map(sparse)
    require(model.keys() == train - omit and len(model) == COUNT and len(points) == 44676 and singles == 0 and
            repeats == 3443 and all((w, h) == ORIGINAL for _, (_, w, h) in model.values()),
            "Room registration or genuine landmark evidence differs")
    order = sorted(model)
    return evidence, sorted(omit), model, points, colors, ids, order, image_sha


def geometry(model, points, colors, ids, names):
    cameras = [model[name] for name in names]
    centers = np.array([-r.T @ t for (r, t), _ in cameras])
    center = np.mean(centers, axis=0)
    radius = float(np.max(np.linalg.norm(centers - center, axis=1)))
    require(np.isfinite(radius) and radius > 1e-8, "Degenerate Room map normalization")
    points = ((points - center) / radius).astype("<f4")
    poses = np.repeat(np.eye(4, dtype="<f4")[None, :, :], COUNT, axis=0)
    k = np.array([raster_intrinsics(intr, (w, h), SIZE) for _, (intr, w, h) in cameras], dtype="<f8")
    for camera, ((r, t), _) in zip(poses, cameras, strict=True):
        camera[:3, :3] = r
        camera[:3, 3] = (r @ center + t) / radius
    require(sha256(poses.tobytes()).hexdigest() == POSE_SHA and sha256(k.tobytes()).hexdigest() == INTRINSICS_SHA,
            "Normalized Room cameras differ from geometry-only preflight")
    eligible = np.zeros(len(points), dtype=bool)
    for camera, (fx, fy, cx, cy) in zip(poses, k, strict=True):
        cam = points @ camera[:3, :3].T + camera[:3, 3]
        z = np.maximum(cam[:, 2], .01)
        x, y = fx * cam[:, 0] / z + cx, fy * cam[:, 1] / z + cy
        eligible |= (cam[:, 2] > .1) & (x >= -.5) & (x < SIZE[0] - .5) & (y >= -.5) & (y < SIZE[1] - .5)
    pool = np.flatnonzero(eligible)
    require(len(pool) == 44676, "Unexpected Room landmark eligibility")
    rows = np.sort(np.random.default_rng(SEED).choice(pool, INITIAL_POINTS, replace=False))
    require(sha256(ids[rows].tobytes()).hexdigest() == POINT_IDS_SHA, "Initial Room landmark IDs differ")
    q = np.zeros((INITIAL_POINTS, 4), dtype="<f4")
    q[:, 0] = 1
    params = dict(means=points[rows], scales=np.full((INITIAL_POINTS, 3), -2.9, dtype="<f4"), quaternions=q,
                  opacities=np.full((INITIAL_POINTS, 1), -.25, dtype="<f4"),
                  sh_coeffs=((np.clip(colors[rows].astype(np.float32) / 255, .02, .98) - .5) /
                             .28209479177387814)[:, None, :],
                  W2C=poses, intrinsics=k)
    with patch.object(initial, "SIZE", SIZE), np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        projected = initial.estimate_initial(params)
    require(projected["max_interactions"] == 512179 and projected["max_padded_interactions"] == 514164 and
            projected["depth_spill_views"] == 0, "Room footprint differs from expected initial envelope")
    return params, dict(center=center.tolist(), radius=radius, landmark_ids_sha256=POINT_IDS_SHA,
                        matrices_sha256=POSE_SHA, intrinsics_sha256=INTRINSICS_SHA, initial_projection=projected)


def source_frames(map_run, names, image_sha, directory):
    views = []
    for index, filename in enumerate(names):
        raw = read_verified(map_run / "train_images" / filename, image_sha[filename], 16 * 2**20)
        with Image.open(BytesIO(raw), formats=("JPEG",)) as image:
            require(image.size == ORIGINAL and image.getexif().get(274, 1) == 1,
                    f"Unexpected orientation or dimensions in authenticated training view {index}")
            frame = image.convert("RGB").resize(SIZE, Image.Resampling.LANCZOS).tobytes()
        require(len(frame) == FRAME_BYTES, "Incorrect resized RGB byte count")
        view_id = f"train-{index:04d}"
        target = view_id + ".rgb"
        (directory / target).write_bytes(frame)
        views.append(dict(id=view_id, role="train", file=target, encoding="rgb8", sha256=sha256(frame).hexdigest()))
    return views


def prepare(map_run, private):
    evidence, omitted, model, points, colors, ids, names, image_sha = inputs(map_run)
    params, provenance = geometry(model, points, colors, ids, names)
    sampler = np.random.default_rng(SEED).permutation(COUNT).tolist()
    require(sha256(canonical(sampler)).hexdigest() == SAMPLER_SHA, "Room sampler differs")
    private.mkdir(mode=0o700)
    protocol = dict(phase=358, scope="registered Room training-only workflow reliability",
                    excluded_missing_roles=omitted, excluded_development=15, excluded_final=41,
                    original_map_status="INCOMPLETE", map_file_sha256=evidence["original_map_sha256"],
                    map_evidence_sha256=EVIDENCE_SHA, map_staging_sha256=STAGED_SHA,
                    split_sha256=evidence["phase325_manifest_sha256"],
                    ordered_training_source=[dict(id=f"train-{index:04d}", role="train", file=name,
                                                  sha256=image_sha[name]) for index, name in enumerate(names)],
                    seed=SEED, sampler_sha256=SAMPLER_SHA, normalized_geometry=provenance,
                    camera_pixel_convention="scale COLMAP corner intrinsics then subtract half a pixel once",
                    resize="full 3:2 RGB Pillow LANCZOS")
    protocol_sha = save(private / "protocol.json", protocol)
    packed = private / "packed"
    source_json = private / "source.json"
    with TemporaryDirectory(prefix="source-frames-", dir=private) as scratch:
        source = Path(scratch)
        geom = source / "geometry.npz"
        np.savez(geom, **params)
        geometry_sha = digest(geom)
        views = source_frames(map_run, names, image_sha, source)
        manifest = dict(version=1, size=list(SIZE), seed=SEED, sampler_order=sampler, protocol_sha256=protocol_sha,
                        geometry=dict(file=geom.name, sha256=geometry_sha), views=views)
        manifest_sha = save(source_json, manifest)
        authored = cli("mlx_gs.pack_prepared_streamed", "--source-dir", source, "--source-manifest", source_json,
                       "--source-manifest-sha256", manifest_sha, "--backend", BACKEND, "--out", packed)
    descriptor_sha = authored["descriptor_sha256"]
    receipt_path = packed / "receipt.json"
    require(authored == json.loads(receipt_path.read_bytes()) and authored["geometry_sha256"] == geometry_sha and
            authored["protocol_sha256"] == protocol_sha and authored["source_manifest_sha256"] == manifest_sha and
            authored["target_bytes"] == 74022912 and authored["target_shards"] == 16,
            "Room packer output differs from preparation")
    descriptor = record(packed / "descriptor.json", descriptor_sha)
    require(descriptor["views"] == [{key: v[key] for key in ("id", "role")} for v in views] and
            descriptor["sampler_order"] == sampler, "Room descriptor order differs")
    storage = packed / "prepared"
    expected_index = b"".join(bytes.fromhex(view["sha256"]) for view in views)
    require((storage / "target-index.bin").read_bytes() == expected_index, "Incorrect Room target index order")
    shard_hashes = {}
    for start in range(0, COUNT, 16):
        shard = storage / f"targets-{start//16:03d}.rgb"
        h = sha256()
        with shard.open("rb") as stream:
            for row in views[start:start + 16]:
                payload = stream.read(FRAME_BYTES)
                require(len(payload) == FRAME_BYTES and sha256(payload).hexdigest() == row["sha256"],
                        "Published Room target bytes differ")
                h.update(payload)
            require(not stream.read(1), "Room shard has extra target bytes")
        shard_hashes[shard.name] = h.hexdigest()
    validation = cli("mlx_gs.prepared_train_streamed", "--descriptor", packed / "descriptor.json",
                     "--descriptor-sha256", descriptor_sha, "--prepared", storage, "--validate-only")
    require(validation["version"] == 3 and validation["status"] == "PASS" and validation["backend"] == BACKEND and
            validation["training_descriptor_sha256"] == descriptor_sha and
            validation["identity"] == authored["checkpoint_identity"] and validation["training_views"] == COUNT and
            validation["target_validation"] == "all_views" and validation["start_step"] == 0,
            "Ordinary Room CPU validation differs")
    return dict(phase=358, status="PASS", original_room_quality_gate="INCOMPLETE_251_OF_255", map_provenance=protocol["map_file_sha256"],
                map_evidence_sha256=EVIDENCE_SHA, raw_staged_manifest_sha256=STAGED_SHA,
                protocol_sha256=protocol_sha, authored_receipt_sha256=digest(receipt_path), source_manifest_sha256=manifest_sha,
                ordered_omitted_train_names=omitted, registered_training_views=COUNT, native_source_size=list(ORIGINAL),
                output_size=list(SIZE), population=len(params["means"]), bytes_per_target=FRAME_BYTES,
                ordered_shard_sha256=shard_hashes, ordered_training_sampler_sha256=SAMPLER_SHA,
                target_bytes=authored["target_bytes"], geometry_sha256=geometry_sha, initial_geometry=provenance,
                target_index_sha256=authored["target_index_sha256"], storage_manifest_sha256=authored["prepared_sha256"],
                corrected_descriptor_sha256=descriptor_sha, preview_camera=views[sampler[0]]["id"],
                cpu_validation=validation, staged_train_reads=COUNT, omitted_train_reads=0, development_reads=0,
                final_reads=0, training_updates=0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase326-run", required=True, type=Path)
    parser.add_argument("--private-dir", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    proof = prepare(args.phase326_run.resolve(strict=True), args.private_dir.resolve())
    with args.out.open("x") as stream:
        json.dump(proof, stream, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")
    print(digest(args.out))
