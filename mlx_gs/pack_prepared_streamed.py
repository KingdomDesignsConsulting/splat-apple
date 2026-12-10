"""Author an authenticated streamed SH0 training bundle from normalized training rasters."""

import argparse
from contextlib import contextmanager
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from mlx_gs import prepared_train, prepared_train_streamed, preview_checkpoint
from mlx_gs.training import directional_identity, keyfix_identity

SOURCE_VERSION = 1
SOURCE_MANIFEST_LIMIT = 4 * preview_checkpoint.DESCRIPTOR_LIMIT
SOURCE_ENCODINGS = {"rgb8", "png", "jpeg"}
TRAINING_FORMATS = {prepared_train.BACKEND: 2, keyfix_identity.BACKEND: 3, directional_identity.BACKEND: 4}


def canonical_json(value):
    return (json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode("utf-8")


def filename(value):
    if (type(value) is not str or not 0 < len(value.encode("utf-8")) <= 255 or not value.isprintable() or
            value in (".", "..") or any(character in value for character in ("/", "\\", ":"))):
        raise ValueError("Expected a regular source file basename")
    return value


def member(value, names):
    preview_checkpoint.require_fields(value, names, "source file")
    filename(value["file"])
    if type(value["sha256"]) is not str or not preview_checkpoint.SHA256.fullmatch(value["sha256"]):
        raise ValueError("Expected a lowercase source SHA-256")


def describe(source, backend):
    preview_checkpoint.require_fields(
        source, ("version", "size", "seed", "sampler_order", "geometry", "protocol_sha256", "views"),
        "source manifest",
    )
    if type(source["version"]) is not int or source["version"] != SOURCE_VERSION:
        raise ValueError("Unsupported source manifest version")
    member(source["geometry"], ("file", "sha256"))
    views = source["views"]
    if type(views) is not list or not 0 < len(views) <= prepared_train.MAX_VIEWS:
        raise ValueError("Unexpected number of source views")
    for view in views:
        member(view, ("id", "role", "file", "sha256", "encoding"))
        if type(view["encoding"]) is not str or view["encoding"] not in SOURCE_ENCODINGS:
            raise ValueError("Expected source encoding rgb8, png or jpeg")
    # The public validator owns role, ID, dimensions, permutation and backend rules.
    descriptor = {key: source[key] for key in ("size", "seed", "sampler_order", "protocol_sha256")}
    if type(backend) is not str or backend not in TRAINING_FORMATS:
        raise ValueError("Unknown streamed training backend")
    descriptor.update(version=TRAINING_FORMATS[backend], backend=backend, prepared_sha256=source["geometry"]["sha256"],
                      views=[dict(id=view["id"], role=view["role"]) for view in views])
    prepared_train.validate_descriptor(descriptor, streamed=True)
    if len(canonical_json(descriptor)) > 2 * preview_checkpoint.DESCRIPTOR_LIMIT:
        raise ValueError("Training descriptor exceeds the streamed descriptor size bound")
    return descriptor


def sync_directory(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def write_bytes(path, value):
    with path.open("xb") as stream:
        stream.write(value)
        stream.flush()
        os.fsync(stream.fileno())
    return sha256(value).hexdigest()


@contextmanager
def source_directory(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        yield fd
    finally:
        os.close(fd)


def rgb_bytes(directory, spec, size):
    frame_bytes = size[0] * size[1] * 3
    encoding = spec["encoding"]
    limit = frame_bytes if encoding == "rgb8" else prepared_train.BUNDLE_LIMIT
    payload = prepared_train_streamed.verified_member(directory, spec["file"], spec["sha256"], limit)
    if encoding == "rgb8":
        if len(payload) != frame_bytes:
            raise ValueError(f"Unexpected RGB byte length for view {spec['id']!r}")
        return payload
    from PIL import Image

    try:
        with Image.open(BytesIO(payload), formats=[encoding.upper()]) as image:
            if (list(image.size) != size or image.mode != "RGB" or getattr(image, "n_frames", 1) != 1 or
                    image.getexif().get(274, 1) != 1):
                raise ValueError(f"Expected an already oriented single-frame RGB {encoding} at the target size")
            return image.tobytes()
    except Image.DecompressionBombError as error:
        raise ValueError("Encoded source exceeds the Pillow raster limit") from error


def pack_targets(directory, sources, size, storage):
    frame_bytes = size[0] * size[1] * 3
    index = bytearray()
    per_shard = prepared_train_streamed.VIEWS_PER_SHARD
    if frame_bytes * min(per_shard, len(sources)) > prepared_train.BUNDLE_LIMIT:
        raise ValueError("Source RGB raster exceeds the prepared shard size bound")
    for start in range(0, len(sources), per_shard):
        destination = storage / f"targets-{start // per_shard:03d}.rgb"
        with destination.open("xb") as output:
            for spec in sources[start:start + per_shard]:
                payload = rgb_bytes(directory, spec, size)
                if len(payload) != frame_bytes:
                    raise ValueError("Decoded RGB length differs from the target dimensions")
                output.write(payload)
                index.extend(sha256(payload).digest())
                del payload
            output.flush()
            os.fsync(output.fileno())
    return write_bytes(storage / "target-index.bin", index)


def stage_bundle(stage, directory, source, base, source_manifest_sha):
    geometry = prepared_train_streamed.verified_member(
        directory, source["geometry"]["file"], source["geometry"]["sha256"], prepared_train.BUNDLE_LIMIT,
    )
    frames = len(source["views"])
    arrays = prepared_train_streamed.read_geometry(geometry, frames)
    geometry_identity = prepared_train.training_identity(base, base["prepared_sha256"])
    for index in range(frames):
        camera_descriptor = prepared_train.preview_descriptor(
            base, geometry_identity, base["prepared_sha256"], arrays, index,
        )
        preview_checkpoint.validate_descriptor(camera_descriptor)
    population = len(arrays["means"])
    del arrays
    storage = stage / "prepared"
    storage.mkdir()
    geometry_sha = write_bytes(storage / "geometry.npz", geometry)
    del geometry
    frame_bytes = base["size"][0] * base["size"][1] * 3
    index_sha = pack_targets(directory, source["views"], base["size"], storage)
    manifest = dict(version=1, format=prepared_train_streamed.FORMAT, geometry_sha256=geometry_sha,
                    target_index_sha256=index_sha)
    storage_sha = write_bytes(storage / "manifest.json", canonical_json(manifest))
    descriptor = dict(base, prepared_sha256=storage_sha)
    descriptor_path = stage / "descriptor.json"
    descriptor_sha = write_bytes(descriptor_path, canonical_json(descriptor))
    with prepared_train_streamed.open_prepared(descriptor_path, descriptor_sha, storage) as (_, prepared):
        prepared["targets"].validate_all()
    encodings = sorted({view["encoding"] for view in source["views"]})
    receipt = dict(
        version=1, status="PASS", source_manifest_sha256=source_manifest_sha,
        descriptor_version=descriptor["version"], checkpoint_identity=prepared_train.training_identity(descriptor, descriptor_sha),
        protocol_sha256=base["protocol_sha256"], descriptor_sha256=descriptor_sha,
        prepared_sha256=storage_sha, geometry_sha256=geometry_sha, target_index_sha256=index_sha,
        size=base["size"], seed=base["seed"], backend=base["backend"], training_views=frames,
        population=population, source_encodings=encodings, target_encoding="rgb8", target_bytes=frames * frame_bytes,
        target_shards=(frames + prepared_train_streamed.VIEWS_PER_SHARD - 1) // prepared_train_streamed.VIEWS_PER_SHARD,
    )
    if any(encoding != "rgb8" for encoding in encodings):
        from PIL import __version__ as pillow_version, features

        codecs = {"png": "zlib", "jpeg": "jpg"}
        receipt["decoder"] = dict(pillow=pillow_version, codecs={
            encoding: features.version_codec(codecs[encoding]) for encoding in encodings if encoding in codecs})
    write_bytes(stage / "receipt.json", canonical_json(receipt))
    sync_directory(storage)
    return receipt


def pack(source_dir, source_manifest, source_manifest_sha, out, *, backend=prepared_train.BACKEND):
    parent = out.parent.resolve(strict=True)
    destination = parent / out.name
    with source_directory(source_dir) as directory:
        source_info = os.fstat(directory)
        inside_source = any(os.path.samestat(source_info, path.stat()) for path in (parent, *parent.parents))
        if inside_source or os.path.lexists(destination):
            raise ValueError("Output must be new and outside the source directory")
        encoded = preview_checkpoint.read_verified(source_manifest, source_manifest_sha, SOURCE_MANIFEST_LIMIT)
        source = json.loads(encoded, object_pairs_hook=preview_checkpoint.unique_object)
        descriptor = describe(source, backend)
        with TemporaryDirectory(prefix=".splat-streamed-pack-", dir=parent) as scratch:
            stage = Path(scratch)
            receipt = stage_bundle(stage, directory, source, descriptor, source_manifest_sha)
            destination.mkdir(mode=0o700)
            os.rename(stage / "prepared", destination / "prepared")
            os.link(stage / "descriptor.json", destination / "descriptor.json")
            sync_directory(destination)
            sync_directory(parent)
            marker = destination / "receipt.json"
            os.link(stage / marker.name, marker)
            try:
                sync_directory(destination)
            except OSError:
                marker.unlink()
                raise
    return receipt


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--source-dir", required=True, type=Path)
    cli.add_argument("--source-manifest", required=True, type=Path)
    cli.add_argument("--source-manifest-sha256", required=True)
    cli.add_argument("--out", required=True, type=Path)
    cli.add_argument("--backend", default=prepared_train.BACKEND, choices=tuple(TRAINING_FORMATS))
    args = cli.parse_args(argv)
    try:
        receipt = pack(args.source_dir, args.source_manifest, args.source_manifest_sha256, args.out, backend=args.backend)
    except (ImportError, OSError, ValueError, MemoryError) as error:
        print(f"Streamed bundle packing failed: {error}", file=sys.stderr)
        return 1
    print(json.dumps(receipt, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
