"""Freeze Phase 292 Bonsai roles without reading any evaluation scores."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import struct


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_json(path):
    return json.loads(path.read_text())


def unpack(stream, form):
    return struct.unpack(form, stream.read(struct.calcsize(form)))


def train_cameras(sparse):
    with (sparse / "cameras.bin").open("rb") as stream:
        count, = unpack(stream, "<Q")
        camera, model, width, height = unpack(stream, "<iiQQ")
        intrinsics = unpack(stream, "<4d")
        if count != 1 or model != 1 or stream.read(1):
            raise ValueError("Expected one PINHOLE training camera")
    views = {}
    with (sparse / "images.bin").open("rb") as stream:
        count, = unpack(stream, "<Q")
        for _ in range(count):
            identity, *pose, camera_id = unpack(stream, "<i7di")
            raw = bytearray()
            for _ in range(1024):
                char = stream.read(1)
                if char == b"\0":
                    break
                if not char:
                    raise EOFError("Truncated camera name")
                raw.extend(char)
            else:
                raise ValueError("Unterminated camera name")
            name = raw.decode()
            keypoints, = unpack(stream, "<Q")
            stream.seek(24 * keypoints, 1)
            if name in views or camera != camera_id:
                raise ValueError("Duplicate or mismatched training camera")
            views[name] = dict(map_image_id=identity, qvec=pose[:4], tvec=pose[4:],
                               image_size=[width, height], intrinsics=intrinsics)
        if stream.read(1):
            raise ValueError("Trailing image records")
    return views


def freeze(study, images, legacy):
    split_path = study / "dec04_split_v1/split.json"
    pose_path = study / "dec04_localization_v1/poses.json"
    sparse = study / "dec04_dataset_v2/sparse/0"
    hashes = {n: sha(sparse / n) for n in ("cameras.bin", "images.bin", "points3D.bin")}
    localization = read_json(pose_path)
    if (sha(split_path) != localization["split_sha256"] or
            any(localization["frozen_map"][n] != h for n, h in hashes.items())):
        raise ValueError("Localization and training-map identities disagree")
    train = train_cameras(sparse)
    poses = localization["poses"]
    split = read_json(split_path)["images"]
    historical = {v["name"] for f in read_json(legacy)["gaussian"]["fixtures"]
                  if f["scene"] == "bonsai" for v in f["views"]}
    training = {r["name"] for r in split if r["split"] == "train"}
    reserved = {r["name"] for r in split if r["split"] == "final"}
    if (set(train) != training or set(poses) != reserved or training & reserved or
            len(split) != 292 or len(training) != 255 or len(reserved) != 37):
        raise ValueError("Unexpected camera set")
    development = (reserved & historical) | set(sorted(reserved - historical)[::3])
    records = []
    seen_hashes = set()
    for record in sorted(split, key=lambda r: r["name"]):
        name = record["name"]
        if Path(name).name != name:
            raise ValueError("Expected a bare image name")
        digest = sha(images / name)
        if digest != record["sha256"] or digest in seen_hashes:
            raise ValueError("Image content changed or duplicated")
        seen_hashes.add(digest)
        if name in training:
            role, camera = "train", train[name]
        else:
            p = poses[name]
            if p["model"] != "PINHOLE":
                raise ValueError("Unsupported localized camera")
            role = "dev" if name in development else "final"
            camera = dict(qvec=p["qvec"], tvec=p["tvec"], image_size=[p["width"], p["height"]],
                          intrinsics=p["params"])
        records.append(dict(name=name, role=role, sha256=digest, **camera))
    return dict(protocol_version=1, views=records, map_sha256=hashes, roles=Counter(r["role"] for r in records),
                split_sha256=sha(split_path), localization_sha256=sha(pose_path), legacy_sha256=sha(legacy),
                scope="Within-acquisition interpolation using localized poses. Prior triangle evaluation used all reserved images.",
                development_rule="Include reserved images seen in legacy 12/20 Gaussian fixtures, plus every third remaining reserved filename starting at zero.",
                settings=dict(size=[256, 192], rgb="Pillow RGB LANCZOS; encoded RGB divided by 255",
                              mask=None, background=[0, 0, 0], seeds=[20402, 20403, 20404],
                              sampler="cycle training records in filename order", loss="frozen Phase 230",
                              objective_reference="2aed0f9d5977ec06f3000fa606b9ffd6970b0906"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("study", "images", "legacy", "out"):
        parser.add_argument("--" + flag, required=True, type=Path)
    args = parser.parse_args()
    result = freeze(args.study, args.images, args.legacy)
    with args.out.open("x") as stream:
        json.dump(result, stream, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")
    print(result["roles"], sha(args.out))
