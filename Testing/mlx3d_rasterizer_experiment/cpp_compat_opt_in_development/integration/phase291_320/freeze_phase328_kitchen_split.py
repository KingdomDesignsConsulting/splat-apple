"""Freeze the Mip-NeRF 360 Kitchen fallback split using only metadata."""

import argparse
from hashlib import sha256
from io import BytesIO
import json
import math
from pathlib import Path
from unittest.mock import patch

import freeze_phase325_room_split as prior

SOURCE_PINS = {
    "sparse/0/cameras.bin": "2c948396bdae5e0ab794fd27a7278ea5bed26257dd8972e90de3c4dd42c86baf",
    "sparse/0/images.bin": "3d5f076e455e891a881d4e7f9af1b487e762408e601b062f3986dde88f3fca2a",
}
INVENTORY_SHA = "787f64c1fc0e4e2afef66e2e40b0d55177a10df97116297a4f7d3e77a9880a6e"
COUNTS = {"train": 255, "dev": 12, "final": 12}
SALT = "splat-apple-phase328-kitchen-split-v1"


def kitchen_camera(blob):
    with BytesIO(blob) as stream:
        count, = prior.unpack(stream, "<Q")
        camera_id, model, width, height = prior.unpack(stream, "<iiQQ")
        params = prior.unpack(stream, "<4d")
        if ((count, camera_id, model, width, height) != (1, 1, 1, 3115, 2078)
                or not all(math.isfinite(v) for v in params) or min(params[:2]) <= 0 or stream.read(1)):
            raise ValueError("Unexpected source Kitchen PINHOLE camera")
    return dict(id=camera_id, model="PINHOLE", size=[width, height], params=list(params))


def freeze(scene):
    metadata = {name: (scene / name).read_bytes() for name in SOURCE_PINS}
    hashes = {name: sha256(blob).hexdigest() for name, blob in metadata.items()}
    if hashes != SOURCE_PINS:
        raise ValueError("Kitchen COLMAP metadata identity differs")
    source_camera = kitchen_camera(metadata["sparse/0/cameras.bin"])
    # Bind only the cohort constants read by the frozen parser and partition.
    # The Room producer on disk and all its defaults remain byte-identical.
    with patch.object(prior, "COUNTS", COUNTS), patch.object(prior, "SALT", SALT):
        records = prior.image_records(metadata["sparse/0/images.bin"], source_camera["id"])
        rows, dev_bins = prior.partition(records)

    image_root = scene / "images_2"
    if not image_root.is_dir() or image_root.is_symlink():
        raise ValueError("Expected the original half-resolution image directory")
    names = sorted(entry.name for entry in image_root.iterdir()
                   if prior.NAME.fullmatch(entry.name) and entry.is_file() and not entry.is_symlink())
    inventory = sha256(("\n".join(names) + "\n").encode("ascii")).hexdigest()
    if set(names) != set(records) or inventory != INVENTORY_SHA:
        raise ValueError("Kitchen registered and half-resolution filename inventories differ")
    if dev_bins != list(range(12)):
        raise ValueError("Require one development and one final image per stratum")
    return dict(
        phase=328,
        scene="Mip-NeRF 360 Kitchen",
        dataset_directory="Scenes/360_v2/kitchen",
        image_variant="images_2",
        scope="Independent fallback scene with within-acquisition interpolation",
        role_counts=COUNTS,
        metadata_source_sha256=hashes,
        source_camera_for_inventory_only=source_camera,
        filename_inventory_sha256=inventory,
        split_rule=dict(
            sort="lexicographic exact ASCII filename",
            strata="12 contiguous bins with edges floor(i*279/12)",
            final="minimum final-domain SHA-256 rank in every bin",
            dev="minimum dev-domain SHA-256 rank of the remaining filenames in every bin",
            train="all remaining filenames; filename order is the control training itinerary",
            dev_strata=dev_bins,
            salt=SALT,
            rank_encoding="SHA256(salt + NUL + role + NUL + exact ASCII filename), ties by filename",
        ),
        protocol=dict(
            pixel_files_opened=0,
            pixel_hashes="Deferred to authorized role-separated staging and evaluation",
            training_map="Fresh train-only staging, feature extraction, matching, registration, calibration "
                         "and triangulation. Audit the database and all registered images and tracks before training.",
            source_sparse="Metadata-only provenance; do not seed training calibration, poses or landmarks from it.",
            dev_pose_policy="Localize on the frozen train-only map with fixed training calibration and geometry.",
            final_pose_policy="Keep the final cohort sealed until a separately authorized evaluation.",
            model_selection="Retain the Phase 321 derivative and predeclared constrained shuffle schedule. "
                            "Preserve the 255-view training denominator and freeze the Kitchen-specific gate before training.",
            camera_provenance="Uses the supplied undistorted images_2 variant. Evaluation cameras are fitted "
                              "against fixed training landmarks, and the upstream rectification provenance is inherited.",
        ),
        views=rows,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    manifest = freeze(args.scene)
    with args.out.open("x") as stream:
        json.dump(manifest, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
