"""Bind a fresh Room training-only fixture to an authenticated dev companion."""

import argparse
from hashlib import sha256
from io import BytesIO
import json
import math
from pathlib import Path
import sys

import numpy as np
from PIL import Image

from phase295_prepare_sh0 import pose, raster_intrinsics
from qualification_common import HERE, ROOT

sys.path.insert(0, str(ROOT))
from mlx_gs import prepared_train, preview_checkpoint as preview
from mlx_gs.prepared_train_streamed import open_prepared
from mlx_gs.training.directional_identity import BACKEND

DOC = HERE/"phase291_320"
DEFAULT_PHASE358 = ROOT/"results/phase291-320/phase358-portable-room-20261209-170635"
PHASE358_READBACK = "1a0f9c4290270700915e756f71347e2a157efea8ff2275b7ab7aca628e30a9b1"
PHASE358_PROVENANCE = "d462eb84e4abb016131018cebe0b952d4e1883c5d6956666f7e53a52b9d003f7"
MAP_EVIDENCE = "410abecf070bbd1516e9ea970cf29b181fd13b67e386dcc6c7c9af3c1dc15fd1"
SPLIT = "adce91b1fb6ee72c700b60c729d5942db96ab9ceb0348292dbe07593f28f8952"
PYCOLMAP_WHEEL = "6f1c0e6c7594caaa5fd3f556a01a349ddeb41f1c5b06579eeb51acb14395f606"
LOCALIZATION_PARENT = "5d56d57292685daedb2ac932b93f8570f8dded8299affa9d3ab8b63106c67973"
LOCALIZATION_SOURCE = "75d0cb78f951e510281a73f187f80ea10c9b1d98841007ef06e0e24cfc1aa98e"
FALLBACK_SCHEDULE = ((48, 1), (72, 1), (72, 2))
V4 = "a6c6a75b83f56901afaf9e282df91ec3f18f99181edb9ffcab8a5a55d681f858"
TRAIN_VIEWS, DEV_VIEWS, FINAL_VIEWS = 251, 15, 41
SIZE, NATIVE_SIZE = (384, 256), (1557, 1038)
FRAME_BYTES = SIZE[0]*SIZE[1]*3
RAW_LIMIT = 16*2**20
METADATA_LIMIT = 1*2**20


def require(condition, message):
    if not condition:
        raise ValueError(message)


def canonical(value):
    return (json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)+"\n").encode()


def checked_json(path, identity, limit=METADATA_LIMIT):
    return json.loads(preview.read_verified(path, identity, limit), object_pairs_hook=preview.unique_object)


def write(path, data):
    with path.open("xb") as stream:
        stream.write(data)
    return sha256(data).hexdigest()


def training_inputs(phase358):
    """Authenticate geometry, camera order and target index without opening any pixels."""
    base = Path(phase358).resolve(strict=True)
    reference = checked_json(DOC/"phase358_room_cpu_readback.json", PHASE358_READBACK)
    independent = checked_json(DOC/"phase358_room_provenance_independent.json", PHASE358_PROVENANCE)
    require(reference["phase"] == independent["phase"] == 358 and reference["status"] == "PASS" and
            independent["status"] == "VERIFIED" and independent["authored_readback_sha256"] == PHASE358_READBACK and
            independent["independently_verified_training_frames"] == TRAIN_VIEWS and
            reference["registered_training_views"] == TRAIN_VIEWS and reference["development_reads"] == 0 and
            reference["final_reads"] == 0 and independent["original_quality_gate"] == "INCOMPLETE_251_OF_255",
            "Phase 358 training provenance differs")
    protocol = checked_json(base/"protocol.json", reference["protocol_sha256"])
    packed = base/"packed"
    old_path = packed/"descriptor.json"
    old_sha = reference["corrected_descriptor_sha256"]
    descriptor = checked_json(old_path, old_sha)
    receipt = checked_json(packed/"receipt.json", reference["authored_receipt_sha256"])
    storage = packed/"prepared"
    manifest = checked_json(storage/"manifest.json", reference["storage_manifest_sha256"])
    ordered_train = protocol["ordered_training_source"]
    require(descriptor["version"] == 3 and descriptor["protocol_sha256"] == reference["protocol_sha256"] and
            protocol["phase"] == 358 and protocol["split_sha256"] == SPLIT and
            protocol["original_map_status"] == "INCOMPLETE" and reference["map_evidence_sha256"] == MAP_EVIDENCE and
            protocol["normalized_geometry"] == reference["initial_geometry"] and
            descriptor["size"] == list(SIZE) and descriptor["seed"] == 20402 and
            receipt["descriptor_sha256"] == old_sha == independent["descriptor_sha256"] and
            descriptor["prepared_sha256"] == reference["storage_manifest_sha256"] == independent["storage_sha256"] and
            manifest["geometry_sha256"] == reference["geometry_sha256"] == independent["geometry_sha256"] and
            manifest["target_index_sha256"] == reference["target_index_sha256"] and
            len(descriptor["views"]) == len(ordered_train) == TRAIN_VIEWS and
            descriptor["views"] == [{key: row[key] for key in ("id", "role")} for row in ordered_train],
            "Prior Room fixture identity, camera frame or role order differs")
    with open_prepared(old_path, old_sha, storage) as (checked, arrays):
        require(checked == descriptor and arrays["means"].shape == (4096, 3) and
                np.all(arrays["intrinsics"] == arrays["intrinsics"][0]),
                "Unexpected Room initialization or shared train-only calibration")
    rebound = dict(descriptor, version=4, backend=BACKEND)
    prepared_train.validate_descriptor(rebound, streamed=True)
    require(sha256(canonical(rebound)).hexdigest() == V4, "Frozen fresh Room directional identity differs")
    return rebound, storage, reference


def localized_views(localization, localization_sha256, reference):
    """Reject incomplete or different localization before any source-image access."""
    frozen_split = checked_json(DOC/"phase325_room_metadata_split.json", SPLIT)
    evidence = checked_json(DOC/"phase326_first_map_independent_readback.json", MAP_EVIDENCE)
    receipt = checked_json(localization, localization_sha256)
    roles = {role: {row["name"] for row in frozen_split["views"] if row["role"] == role}
             for role in ("train", "dev", "final")}
    omitted = {row["name"] for row in evidence["missing_training_views"]}
    registered = roles["train"] - omitted
    roster = sorted(roles["dev"])
    poses = receipt["poses"]
    audit = receipt["map_audit"]
    fallback = receipt.get("attempt") == "ranked_fallback"
    require(len(registered) == TRAIN_VIEWS and len(roster) == DEV_VIEWS and len(roles["final"]) == FINAL_VIEWS and
            not (roles["train"] & roles["dev"] or roles["train"] & roles["final"] or roles["dev"] & roles["final"]) and
            receipt["phase"] == 391 and receipt["status"] == "PASS" and not receipt["rejected"] and
            receipt["source_train_reads"] == receipt["final_reads"] == 0 and receipt["final_roles_sealed"] == FINAL_VIEWS and
            receipt["phase325_manifest_sha256"] == SPLIT and receipt["phase326_map_evidence_sha256"] == MAP_EVIDENCE and
            receipt["phase358_provenance_sha256"] == PHASE358_PROVENANCE and
            receipt["map_files_sha256"] == evidence["original_map_sha256"] == reference["map_provenance"] and
            receipt["database_sha256"] == evidence["db_sha256_after_mapping"] and
            receipt["pycolmap_wheel_sha256"] == PYCOLMAP_WHEEL and
            receipt["calibration_refined"] is receipt["legacy_pose_or_calibration_seed"] is
            receipt["train_database_changed"] is False and
            receipt["original_full_map_gate"] == "INCOMPLETE_251_OF_255" and
            sorted(receipt["omitted_unregistered_training"]) == sorted(omitted) and
            audit["registered_training_images"] == TRAIN_VIEWS and audit["database_training_images"] == len(roles["train"]) and
            audit["points"] == 44676 and set(poses) == set(roster) and
            (receipt["dev_reads"] == 3 and receipt["cumulative_dev_reads"] == DEV_VIEWS+3 if fallback else
             receipt["dev_reads"] == DEV_VIEWS),
            "Missing verified 15-view localization on the frozen registered Room subset")
    fallback_names = set()
    for name in roster:
        row = poses[name]
        quality = row["quality"]
        neighbors = row["neighbors"]
        require(Path(name).name == name and name not in (".", "..") and row["name"] == name and row["role"] == "dev" and
                row["model"] == "PINHOLE" and row["image_size"] == list(NATIVE_SIZE) and
                isinstance(row["sha256"], str) and preview.SHA256.fullmatch(row["sha256"]) and
                len(neighbors) == len(set(neighbors)) and len(neighbors) in (24, 48, 72) and
                set(neighbors) <= registered and
                quality["matches"] >= quality["inliers"] >= 50 and
                .25 <= quality["inlier_ratio"] <= 1 and
                0 <= quality["median_error_px"] <= quality["p95_error_px"] <= 4.0 and
                4 <= quality["occupied_cells"] <= 16 and len(quality["image_span"]) == 2 and
                all(math.isfinite(span) and span >= .15 for span in quality["image_span"]),
                "Localized Room calibration, neighbors, role or acceptance bounds differ")
        if len(neighbors) > 24:
            fallback_names.add(name)
    require(len(fallback_names) == (3 if fallback else 0),
            "Localization did not preserve the preregistered 24-neighbor cohort and fallback scope")
    if fallback:
        schedule = [dict(neighbor_count=count, minimum_distinct_neighbor_votes=votes)
                    for count, votes in FALLBACK_SCHEDULE]
        require(receipt["parent_localization_sha256"] == LOCALIZATION_PARENT and
                receipt["parent_localizer_sha256"] == LOCALIZATION_SOURCE and
                receipt["carried_accepted_poses"] == 12 and receipt["fresh_gate_rows"] == 3 and
                receipt["distinct_dev_images"] == DEV_VIEWS and receipt["fallback_schedule"] == schedule and
                set(receipt["fallback_attempts"]) == fallback_names, "Localization fallback provenance differs")
        for name in fallback_names:
            attempts = receipt["fallback_attempts"][name]
            require(0 < len(attempts) <= len(FALLBACK_SCHEDULE) and
                    [(row["neighbor_count"], row["minimum_distinct_neighbor_votes"]) for row in attempts]
                    == list(FALLBACK_SCHEDULE[:len(attempts)]) and
                    [row["accepted"] for row in attempts] == [False]*(len(attempts)-1) + [True] and
                    attempts[-1]["neighbor_count"] == len(poses[name]["neighbors"]) and
                    attempts[-1]["quality"] == poses[name]["quality"],
                    "A fallback development pose differs from its accepted attempt")
    return [poses[name] for name in roster]


def development_cameras(poses, phase358, reference):
    normalized = reference["initial_geometry"]
    center = np.asarray(normalized["center"], dtype=np.float64)
    radius = normalized["radius"]
    require(center.shape == (3,) and np.isfinite(center).all() and math.isfinite(radius) and radius > 1e-8,
            "Invalid frozen training camera normalization")
    packed = Path(phase358)/"packed"
    with open_prepared(packed/"descriptor.json", reference["corrected_descriptor_sha256"], packed/"prepared") as (_, arrays):
        training_calibration = arrays["intrinsics"][0].copy()
    cameras = []
    for index, row in enumerate(poses):
        k = raster_intrinsics(row["intrinsics"], NATIVE_SIZE, SIZE)
        require(np.array_equal(k, training_calibration), "Development calibration differs from the fixed Room camera")
        rotation, translation = pose(row["qvec"], row["tvec"])
        w2c = np.eye(4, dtype=np.float32)
        w2c[:3, :3] = rotation
        w2c[:3, 3] = (rotation @ center + translation)/radius
        camera = dict(id=f"dev-{index:04d}", role="dev", size=list(SIZE), intrinsics=k.tolist(), w2c=w2c.tolist())
        # The scorer will replace the validation digest with its authenticated snapshot digest.
        preview.validate_descriptor(dict(version=2, renderer=preview.KEYFIX_RENDERER, checkpoint_sha256=V4,
                                         identity=prepared_train.training_identity(
                                             {"version": 4, "backend": BACKEND}, V4),
                                         provenance={"protocol_sha256": reference["protocol_sha256"],
                                                     "prepared_sha256": reference["storage_manifest_sha256"]},
                                         camera=camera))
        cameras.append(camera)
    return cameras


def assemble(phase358, localization, localization_sha256, images, out):
    descriptor, _, reference = training_inputs(phase358)
    poses = localized_views(localization, localization_sha256, reference)
    cameras = development_cameras(poses, phase358, reference)
    out.mkdir(mode=0o700, exist_ok=False)
    development = out/"development"
    development.mkdir(mode=0o700)
    views = []
    for row, camera in zip(poses, cameras, strict=True):
        raw = preview.read_verified(images/row["name"], row["sha256"], RAW_LIMIT)
        with Image.open(BytesIO(raw), formats=("JPEG",)) as image:
            require(image.size == NATIVE_SIZE and image.getexif().get(274, 1) == 1,
                    "Room development JPEG changed dimensions or orientation")
            rgb = image.convert("RGB").resize(SIZE, Image.Resampling.LANCZOS).tobytes()
        require(len(rgb) == FRAME_BYTES, "Unexpected development RGB8 payload")
        filename = camera["id"]+".rgb"
        views.append(dict(**camera, file=filename, target_sha256=write(development/filename, rgb),
                          source_sha256=row["sha256"]))
    manifest = dict(version=1, phase=392, size=list(SIZE), localization_sha256=localization_sha256,
                    phase325_manifest_sha256=SPLIT, views=views)
    dev_sha = write(development/"manifest.json", canonical(manifest))
    require(write(out/"descriptor.json", canonical(descriptor)) == V4, "Published Room descriptor differs")
    receipt = dict(phase=392, status="PASS", descriptor_sha256=V4, prepared_sha256=descriptor["prepared_sha256"],
                   protocol_sha256=descriptor["protocol_sha256"], development_manifest_sha256=dev_sha,
                   localization_sha256=localization_sha256, training_views=TRAIN_VIEWS, development_views=DEV_VIEWS,
                   final_roles_sealed=FINAL_VIEWS, final_reads=0, training_source_reads=0, dev_source_reads=DEV_VIEWS,
                   scope="251 registered training views and fixed development poses within the Room acquisition")
    return dict(receipt, receipt_sha256=write(out/"receipt.json", canonical(receipt)))


def inputs(folder, expected_receipt_sha256, phase358=DEFAULT_PHASE358):
    """Verify assembled metadata only. Scorers authenticate RGB8 separately when needed."""
    folder = Path(folder).resolve(strict=True)
    descriptor, storage, _ = training_inputs(phase358)
    receipt = checked_json(folder/"receipt.json", expected_receipt_sha256)
    path = folder/"descriptor.json"
    manifest = checked_json(folder/"development/manifest.json", receipt["development_manifest_sha256"])
    require(checked_json(path, V4) == descriptor and receipt["phase"] == manifest["phase"] == 392 and
            receipt["status"] == "PASS" and receipt["descriptor_sha256"] == V4 and
            receipt["prepared_sha256"] == descriptor["prepared_sha256"] and
            receipt["protocol_sha256"] == descriptor["protocol_sha256"] and
            receipt["training_views"] == TRAIN_VIEWS and receipt["development_views"] == DEV_VIEWS and
            receipt["final_reads"] == receipt["training_source_reads"] == 0 and
            receipt["final_roles_sealed"] == FINAL_VIEWS and receipt["dev_source_reads"] == DEV_VIEWS and
            manifest["version"] == 1 and manifest["size"] == list(SIZE) and
            manifest["phase325_manifest_sha256"] == SPLIT and
            manifest["localization_sha256"] == receipt["localization_sha256"] and len(manifest["views"]) == DEV_VIEWS,
            "Assembled Room training or development provenance differs")
    for index, row in enumerate(manifest["views"]):
        expected = f"dev-{index:04d}"
        require(row["id"] == expected and row["role"] == "dev" and row["size"] == list(SIZE) and
                row["file"] == expected+".rgb" and all(preview.SHA256.fullmatch(row[key])
                                                       for key in ("source_sha256", "target_sha256")),
                "Unexpected prepared development camera or target identity")
    return path, storage, descriptor, receipt, manifest


def read_target(folder, row):
    """Read only a named authenticated development RGB8 frame for scoring."""
    identifier = row["id"]
    require(identifier in {f"dev-{index:04d}" for index in range(DEV_VIEWS)} and row["role"] == "dev" and
            row["file"] == identifier+".rgb", "Evaluation can open only admitted development targets")
    rgb = preview.read_verified(Path(folder)/"development"/row["file"], row["target_sha256"], FRAME_BYTES)
    require(len(rgb) == FRAME_BYTES, "Prepared development target has an unexpected byte count")
    return np.frombuffer(rgb, dtype=np.uint8).reshape(SIZE[1], SIZE[0], 3)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--phase358", type=Path, default=DEFAULT_PHASE358)
    cli.add_argument("--preflight", action="store_true")
    cli.add_argument("--localization", type=Path)
    cli.add_argument("--localization-sha256")
    cli.add_argument("--images", type=Path)
    cli.add_argument("--out", type=Path)
    args = cli.parse_args()
    if args.preflight:
        descriptor, _, _ = training_inputs(args.phase358)
        print(json.dumps(dict(status="PASS", phase=392, descriptor_sha256=V4,
                              training_views=len(descriptor["views"]), source_image_reads=0), sort_keys=True))
        return
    if not all((args.localization, args.localization_sha256, args.images, args.out)):
        cli.error("--localization, --localization-sha256, --images and --out are required for assembly")
    print(json.dumps(assemble(args.phase358, args.localization, args.localization_sha256,
                             args.images, args.out), sort_keys=True))


if __name__ == "__main__":
    main()
