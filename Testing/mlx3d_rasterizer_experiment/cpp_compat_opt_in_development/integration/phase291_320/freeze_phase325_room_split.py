"""Freeze the Mip-NeRF 360 Room image partition using metadata only."""

import argparse
from hashlib import sha256
from io import BytesIO
import json
import math
from pathlib import Path
import re
import struct


SOURCE_PINS = {
    "sparse/0/cameras.bin": "affcfac9e8af524b36c6acdffa6d0bb19a1c3c05833f40d2453e28083058b0ba",
    "sparse/0/images.bin": "92833c78b3f0ddc41e7027b573e201f2527b9945a0d693f3e866f4769d6f03c4",
}
COUNTS = {"train": 255, "dev": 15, "final": 41}
NAME = re.compile(r"DSCF[0-9]{4}\.JPG")
SALT = "splat-apple-phase325-room-split-v1"


def unpack(file, format_string):
    size = struct.calcsize(format_string)
    raw = file.read(size)
    if len(raw) != size:
        raise ValueError("Truncated COLMAP metadata")
    return struct.unpack(format_string, raw)


def camera(blob):
    with BytesIO(blob) as stream:
        count, = unpack(stream, "<Q")
        if count != 1:
            raise ValueError("Expected exactly one registered camera")
        camera_id, model, width, height = unpack(stream, "<iiQQ")
        if camera_id != 1 or model != 1 or (width, height) != (3114, 2075):
            raise ValueError("Unexpected source PINHOLE camera")
        params = unpack(stream, "<4d")
        if not all(math.isfinite(v) for v in params) or min(params[:2]) <= 0 or stream.read(1):
            raise ValueError("Invalid source camera parameters")
    return dict(id=camera_id, model="PINHOLE", size=[width, height], params=list(params))


def read_name(stream):
    raw = bytearray()
    for _ in range(32):
        char = stream.read(1)
        if char == b"\0":
            result = raw.decode("ascii")
            if NAME.fullmatch(result):
                return result
            break
        if not char:
            break
        raw.extend(char)
    raise ValueError("Unexpected Room image name")


def image_records(blob, camera_id):
    byte_count = len(blob)
    records = {}
    ids = set()
    with BytesIO(blob) as stream:
        count, = unpack(stream, "<Q")
        if count != sum(COUNTS.values()):
            raise ValueError("Unexpected registered image count")
        for _ in range(count):
            image_id, *pose, observed_camera = unpack(stream, "<i7di")
            name = read_name(stream)
            values, = unpack(stream, "<Q")
            next_offset = stream.tell() + values * 24
            if (image_id <= 0 or image_id in ids or name in records or observed_camera != camera_id
                    or not all(math.isfinite(v) for v in pose)
                    or abs(sum(v*v for v in pose[:4]) - 1) > 1e-8 or next_offset > byte_count):
                raise ValueError("Invalid registered image metadata")
            stream.seek(next_offset)
            ids.add(image_id)
            records[name] = image_id
        if stream.tell() != byte_count:
            raise ValueError("Unconsumed COLMAP metadata")
    return records


def rank(name, role):
    return sha256(f"{SALT}\0{role}\0{name}".encode("ascii")).digest(), name


def partition(records):
    names = sorted(records)
    bins = COUNTS["final"]
    development = COUNTS["dev"]
    dev_bins = [(2*i + 1) * bins // (2*development) for i in range(development)]
    rows = []
    for index in range(bins):
        subset = names[index*len(names)//bins:(index+1)*len(names)//bins]
        final = min(subset, key=lambda name: rank(name, "final"))
        remaining = [name for name in subset if name != final]
        dev = min(remaining, key=lambda name: rank(name, "dev")) if index in dev_bins else None
        for name in subset:
            role = "final" if name == final else "dev" if name == dev else "train"
            rows.append(dict(name=name, role=role, stratum=index, metadata_image_id=records[name]))
    for role, count in COUNTS.items():
        if sum(row["role"] == role for row in rows) != count:
            raise ValueError("Frozen population did not match partition sizes")
    return rows, dev_bins


def freeze(scene):
    # Only COLMAP metadata is opened. Image directory entries are enumerated by
    # filename; the corresponding pixel files are neither opened nor hashed.
    metadata = {name: (scene / name).read_bytes() for name in SOURCE_PINS}
    hashes = {name: sha256(blob).hexdigest() for name, blob in metadata.items()}
    if hashes != SOURCE_PINS:
        raise ValueError("Room COLMAP metadata identity differs")
    source_camera = camera(metadata["sparse/0/cameras.bin"])
    records = image_records(metadata["sparse/0/images.bin"], source_camera["id"])
    target_names = {
        path.name for path in (scene / "images_2").iterdir()
        if NAME.fullmatch(path.name) and path.is_file() and not path.is_symlink()
    }
    if target_names != set(records):
        raise ValueError("Registered images and half-resolution image filenames differ")
    entries, dev_bins = partition(records)
    return dict(
        phase=325,
        scene="Mip-NeRF 360 Room",
        dataset_directory="Scenes/360_v2/room",
        image_variant="images_2",
        scope="Independent scene with within-acquisition interpolation",
        role_counts=COUNTS,
        metadata_source_sha256=hashes,
        source_camera_for_inventory_only=source_camera,
        filename_inventory_sha256=sha256(("\n".join(sorted(target_names)) + "\n").encode("ascii")).hexdigest(),
        split_rule=dict(
            sort="lexicographic exact ASCII filename",
            strata="41 contiguous equal-count bins with edges floor(i*311/41)",
            final="minimum domain-separated SHA-256 rank in every bin",
            dev="minimum dev-domain SHA-256 rank of the remaining filenames in selected dev bins",
            train="all remaining filenames; filename order is the control training itinerary",
            dev_strata=dev_bins,
            salt=SALT,
            rank_encoding="SHA256(salt + NUL + role + NUL + exact ASCII filename), ties by filename",
        ),
        protocol=dict(
            pixel_files_opened=0,
            pixel_hashes="Deferred to authorized role-separated staging and evaluation",
            training_map="Fresh train-only image staging, feature extraction, matching, registration, calibration "
                         "and triangulation. Audit all database and track/reference images before training.",
            source_sparse="Forbidden for initialization, training and pose seeding. Source camera is metadata only.",
            dev_pose_policy="Localize against the frozen train-only map without allowing map updates.",
            final_pose_policy="Localize against the frozen train-only map during authorized sealed evaluation.",
            model_selection="Preselected Phase 321 trainer and schedule pair. Final evaluation only after "
                            "the candidate and route are frozen and the independent staging/map audit passes.",
            camera_provenance="Uses the supplied undistorted image variant; upstream rectification provenance "
                              "is inherited. Evaluation camera fitting uses reserved images against fixed landmarks.",
        ),
        views=entries,
    )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--scene", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    manifest = freeze(args.scene)
    with args.out.open("x") as stream:
        json.dump(manifest, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
