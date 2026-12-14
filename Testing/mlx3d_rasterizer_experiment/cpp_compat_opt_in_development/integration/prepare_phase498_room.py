"""Prepare the audited 255-camera training-only Room reconstruction for public v3 validation."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from phase295_prepare_sh0 import raster_intrinsics, read_map, require
from prepare_phase358_room_reliability import (
    BACKEND, FRAME_BYTES, INITIAL_POINTS as CONTROL_ROWS, ORIGINAL, SEED, SIZE, STAGED_SHA,
    canonical, cli, initial, record, save, source_frames,
)
from qualification_common import HERE, digest

INITIAL_POINTS = 6144
COUNT = 255
PREVIEW = 251
AUDITOR = "129a890696bbe6eafc728a2d7f6b8d34e2cbb33662c453b82029f47cc7116256"
SPLIT = "adce91b1fb6ee72c700b60c729d5942db96ab9ceb0348292dbe07593f28f8952"
FILES = {"cameras", "frames", "images", "points3D", "rigs"}
ADDED = [f"DSCF{i}.JPG" for i in range(4973, 4977)]


def check_files(sparse, pins):
    require(sparse.resolve(strict=True) == sparse and
            all(not (sparse / name).is_symlink() and digest(sparse / name) == pin
                for name, pin in pins.items()), "Candidate model changed")


def inputs(original, candidate, audit, audit_sha):
    control = record(audit, audit_sha)
    require(control["phase"] == "475G" and control["status"] == "PASS" and
            control["source_sha256"] == AUDITOR == digest(HERE / "phase291_320/audit_phase475_room.py") and
            control["gates"]["stored_error_identity"] is True and
            control["candidate"]["input_sha256"] == control["registration"]["receipt_sha256"] and
            control["scope"] == "serialized_geometry" and control["split_sha256"] == SPLIT and
            control["pixel_reads"] == 0 and control["candidate"]["registered"] == COUNT and
            all(control["gates"][key] is True for key in ["registration", "training", "mean", "p95", *ADDED]),
            "Require a reviewed complete geometry audit")
    receipt_sha = control["candidate"]["receipt_sha256"]
    receipt = record(candidate / "receipt.json", receipt_sha)
    hashes = control["candidate"]["sha256"]
    require(set(hashes) == FILES, "Candidate file set differs")
    pins = {k + ".bin": v for k, v in hashes.items()}
    require(receipt["phase"] == "475F" and receipt["status"] == "PASS" and
            receipt["input_sha256"] == control["registration"]["receipt_sha256"] and
            receipt["quality"]["passed"] and receipt["heldout_reads"] == 0 and
            receipt["hashes"] == pins, "Candidate refinement does not match reviewed audit")
    sparse = candidate / "sparse/0"
    check_files(sparse, pins)
    split = record(HERE / "phase291_320/phase325_room_metadata_split.json", SPLIT)
    train = sorted(v["name"] for v in split["views"] if v["role"] == "train")
    staged = record(original / "staged.json", STAGED_SHA)["training_views"]
    require(len(set(train)) == len(train) == COUNT and train[PREVIEW:] == ADDED and
            train == receipt["registered_names"] == [r["name"] for r in staged] and
            all(Path(n).name == n for n in train) and
            (original / "train_images").resolve(strict=True) == original / "train_images",
            "Training-only split, preview slot or staging differs")
    model, points, colors, ids, _, singles = read_map(sparse)
    require(sorted(model) == train and singles == 0 and len(points) == control["candidate"]["points"]
            and all((w, h) == ORIGINAL for _, (_, w, h) in model.values()), "Model differs from audit")
    return pins, receipt_sha, train, {r["name"]: r["sha256"] for r in staged}, model, points, colors, ids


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
    eligible = np.zeros(len(points), dtype=bool)
    for camera, (fx, fy, cx, cy) in zip(poses, k, strict=True):
        cam = points @ camera[:3, :3].T + camera[:3, 3]
        z = np.maximum(cam[:, 2], .01)
        x, y = fx * cam[:, 0] / z + cx, fy * cam[:, 1] / z + cy
        eligible |= (cam[:, 2] > .1) & (x >= -.5) & (x < SIZE[0] - .5) & (y >= -.5) & (y < SIZE[1] - .5)
    pool = np.flatnonzero(eligible)
    require(len(pool) >= INITIAL_POINTS, "Unexpected Room landmark eligibility")
    rng = np.random.default_rng(SEED)
    base = np.sort(rng.choice(pool, CONTROL_ROWS, replace=False))
    remaining = np.setdiff1d(pool, base)
    rows = np.r_[base, np.sort(rng.choice(remaining, INITIAL_POINTS - CONTROL_ROWS, replace=False))]
    require(CONTROL_ROWS == 4096 and len(np.unique(rows)) == INITIAL_POINTS, "Landmark row collision")
    q = np.zeros((INITIAL_POINTS, 4), dtype="<f4")
    q[:, 0] = 1
    params = dict(means=points[rows], scales=np.full((INITIAL_POINTS, 3), -2.9, dtype="<f4"), quaternions=q,
                  opacities=np.full((INITIAL_POINTS, 1), -.25, dtype="<f4"),
                  sh_coeffs=((np.clip(colors[rows].astype(np.float32) / 255, .02, .98) - .5) /
                             .28209479177387814)[:, None, :],
                  W2C=poses, intrinsics=k)
    with patch.object(initial, "SIZE", SIZE), np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        projected = initial.estimate_initial(params)
    require(projected["views"] == COUNT and projected["interaction_cap"] == 2_000_000 and
            projected["initial_gate"] and projected["depth_spill_views"] == 0 and
            max(projected["max_interactions"], projected["max_padded_interactions"]) <= 2_000_000,
            "Initial geometry exceeds the qualified interaction or depth envelope")
    return params, dict(control_rows=CONTROL_ROWS, control_landmark_sha256=sha256(ids[base].tobytes()).hexdigest(),
                        center=center.tolist(), radius=radius, eligible_landmarks=len(pool),
                        landmark_ids_sha256=sha256(ids[rows].tobytes()).hexdigest(),
                        matrices_sha256=sha256(poses.tobytes()).hexdigest(),
                        intrinsics_sha256=sha256(k.tobytes()).hexdigest(), initial_projection=projected)


def prepare(map_run, candidate, audit, audit_sha, private):
    private.mkdir(mode=0o700)
    pins, receipt_sha, names, image_sha, model, points, colors, ids = inputs(map_run, candidate, audit, audit_sha)
    params, provenance = geometry(model, points, colors, ids, names)
    control = map_run.parent / "phase475g-pack-20261214-184244"
    prior = record(control / "report.json", "c25a666978e5635f4627144cecb6aa0b2fe5b5f5772d73f449c9b0ee8c79bec6")
    verify = control / "packed" / "prepared" / "geometry.npz"
    require(digest(verify)==prior["geometry_sha256"] and prior["population"]==CONTROL_ROWS
            and provenance["control_landmark_sha256"]==prior["initial_geometry"]["landmark_ids_sha256"]
            and prior["audit_sha256"]==audit_sha and prior["map_provenance"]==pins, "Control identity")
    with np.load(verify, allow_pickle=False) as first:
        require(set(first.files)==set(params) and
                all(first[key].dtype==params[key].dtype and first[key].tobytes()==params[key][:len(first[key])].tobytes()
                    for key in first.files), "Control prefix, intrinsics or camera order changed")
    sampler = np.random.default_rng(SEED).permutation(COUNT).tolist()
    sampler_sha = sha256(canonical(sampler)).hexdigest()
    protocol = dict(phase="498", scope="Room training-only fresh audited reconstruction",
                    excluded_missing_roles=[], excluded_development=15, excluded_final=41,
                    map_file_sha256=pins, audit_sha256=audit_sha, candidate_receipt_sha256=receipt_sha,
                    map_staging_sha256=STAGED_SHA, split_sha256=SPLIT,
                    ordered_training_source=[dict(id=f"train-{index:04d}", role="train", file=name,
                                                  sha256=image_sha[name]) for index, name in enumerate(names)],
                    seed=SEED, sampler_sha256=sampler_sha, normalized_geometry=provenance,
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
    require(authored == json.loads(receipt_path.read_bytes()) and authored["status"] == "PASS" and
            authored["population"] == INITIAL_POINTS and authored["training_views"] == COUNT and authored["geometry_sha256"] == geometry_sha and
            authored["protocol_sha256"] == protocol_sha and authored["source_manifest_sha256"] == manifest_sha and
            authored["target_bytes"] == COUNT * FRAME_BYTES and authored["target_shards"] == 16,
            "Room packer output differs from preparation")
    descriptor = record(packed / "descriptor.json", descriptor_sha)
    require(descriptor["views"] == [{key: v[key] for key in ("id", "role")} for v in views] and
            descriptor["sampler_order"] == sampler, "Room descriptor order differs")
    storage = packed / "prepared"
    require(digest(storage / "geometry.npz") == geometry_sha and
            digest(storage / "manifest.json") == descriptor["prepared_sha256"] == authored["prepared_sha256"] and
            digest(storage / "target-index.bin") == authored["target_index_sha256"], "Stored identities differ")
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
    check_files(candidate / "sparse/0", pins)
    require(digest(candidate / "receipt.json") == receipt_sha and digest(audit) == audit_sha and
            digest(map_run / "staged.json") == STAGED_SHA, "Source proof changed")
    require(prior["ordered_training_sampler_sha256"]==sampler_sha and
            prior["target_index_sha256"]==authored["target_index_sha256"] and
            prior["ordered_shard_sha256"]==shard_hashes and prior["target_bytes"]==authored["target_bytes"],
            "Control targets or sampler differ")
    return dict(phase="498", status="PASS", original_room_quality_gate="INCOMPLETE_251_OF_255",
                map_provenance=pins, audit_sha256=audit_sha, candidate_receipt_sha256=receipt_sha,
                map_evidence_sha256=audit_sha, raw_staged_manifest_sha256=STAGED_SHA, split_sha256=SPLIT,
                protocol_sha256=protocol_sha, authored_receipt_sha256=digest(receipt_path), source_manifest_sha256=manifest_sha,
                ordered_omitted_train_names=[], registered_training_views=COUNT, native_source_size=list(ORIGINAL),
                output_size=list(SIZE), population=len(params["means"]), bytes_per_target=FRAME_BYTES,
                ordered_shard_sha256=shard_hashes, ordered_training_sampler_sha256=sampler_sha,
                target_bytes=authored["target_bytes"], geometry_sha256=geometry_sha, initial_geometry=provenance,
                target_index_sha256=authored["target_index_sha256"], storage_manifest_sha256=authored["prepared_sha256"],
                corrected_descriptor_sha256=descriptor_sha, preview_camera=views[PREVIEW]["id"],
                cpu_validation=validation, staged_train_reads=COUNT, omitted_train_reads=0, development_reads=0,
                final_reads=0, training_updates=0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("original-run", "candidate", "audit", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--audit-sha256", required=True)
    args = parser.parse_args()
    os.umask(0o077)
    original = args.original_run.resolve(strict=True)
    candidate = args.candidate.resolve(strict=True)
    require(args.out.parent.resolve(strict=True) == candidate.parent == original.parent,
            "Use a fresh sibling in the private results directory")
    report = prepare(original, candidate, args.audit, args.audit_sha256, args.out.absolute())
    print(save(args.out / "report.json", report))
