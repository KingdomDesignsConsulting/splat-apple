"""Train or resume a prepared SH0 run with authenticated, random-access RGB8 targets."""

import argparse
from contextlib import contextmanager
from hashlib import sha256
from io import BytesIO
import json
import math
import os
from pathlib import Path
import stat
import sys
from tempfile import TemporaryDirectory
from zipfile import BadZipFile, ZIP_STORED, ZipFile

import numpy as np

from mlx_gs import prepared_train as v1
from mlx_gs import preview_checkpoint as preview
from mlx_gs.training import practical_checkpoint as codec


FORMAT = "rgb8-packed16-v1"
VIEWS_PER_SHARD = 16
GEOMETRY_DTYPES = {key: dtype for key, dtype in v1.ARRAY_DTYPES.items() if key != "targets"}


@contextmanager
def regular_file(directory, name):
    flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
    with os.fdopen(os.open(name, flags, dir_fd=directory), "rb") as stream:
        info = os.fstat(stream.fileno())
        if not stat.S_ISREG(info.st_mode):
            raise ValueError(f"Expected a regular prepared file: {name}")
        yield stream, info.st_size


def verified_member(directory, name, expected, limit):
    if type(expected) is not str or preview.SHA256.fullmatch(expected) is None:
        raise ValueError(f"Invalid SHA-256 for {name}")
    with regular_file(directory, name) as (stream, size):
        if not 0 < size <= limit:
            raise ValueError(f"Unexpected prepared file size: {name}")
        payload = stream.read(size + 1)
    if len(payload) != size or sha256(payload).hexdigest() != expected:
        raise ValueError(f"Prepared file identity differs: {name}")
    return payload


def read_geometry(data, views):
    """Verify the seven geometry arrays before allocating NumPy views over their bytes."""
    shapes = dict(W2C=(views, 4, 4), intrinsics=(views, 4))
    arrays = {}
    try:
        with ZipFile(BytesIO(data)) as bundle:
            members = bundle.infolist()
            if (len(members) != len(GEOMETRY_DTYPES) or
                    {m.filename for m in members} != {f"{key}.npy" for key in GEOMETRY_DTYPES} or
                    any(m.compress_type != ZIP_STORED or m.file_size != m.compress_size for m in members)):
                raise ValueError("Expected seven stored NumPy geometry arrays")
            for name, dtype in GEOMETRY_DTYPES.items():
                member = bundle.getinfo(name + ".npy")
                with bundle.open(member) as stream:
                    if np.lib.format.read_magic(stream) != (1, 0):
                        raise ValueError(f"Expected a NumPy v1.0 geometry array: {name}")
                    shape, fortran, declared_dtype = np.lib.format.read_array_header_1_0(stream)
                    if name == "means":
                        if not shape or not v1.POLICY["min_points"] <= shape[0] <= v1.POLICY["max_points"]:
                            raise ValueError("Initial population outside prepared bounds")
                        shapes.update({field: (shape[0], *tail) for field, tail in zip(codec.FIELDS, codec.SHAPES)})
                    if shape != shapes[name] or declared_dtype != dtype or fortran:
                        raise ValueError(f"Unexpected prepared geometry layout: {name}")
                    length = math.prod(shape) * dtype.itemsize
                    if length > v1.BUNDLE_LIMIT or member.file_size != stream.tell() + length:
                        raise ValueError(f"Unexpected geometry payload length: {name}")
                    raw = stream.read(length)
                if len(raw) != length:
                    raise ValueError(f"Truncated geometry payload: {name}")
                array = np.frombuffer(raw, dtype=dtype).reshape(shape)
                if not np.isfinite(array).all():
                    raise ValueError(f"Nonfinite prepared geometry: {name}")
                arrays[name] = array
    except (BadZipFile, EOFError) as error:
        raise ValueError(f"Invalid prepared geometry archive: {error}") from error
    return arrays


class Targets:
    """View indices address fixed shard slots. Authenticate the bytes returned to the trainer."""

    def __init__(self, directory, descriptor, hashes):
        self.directory = directory
        self.count = len(descriptor["views"])
        self.width, self.height = descriptor["size"]
        self.frame_bytes = self.width * self.height * 3
        if len(hashes) != 32 * self.count:
            raise ValueError("Unexpected target digest count")
        self.hashes = hashes
        for shard in range((self.count + VIEWS_PER_SHARD - 1) // VIEWS_PER_SHARD):
            with self.open_shard(shard):
                pass

    @contextmanager
    def open_shard(self, shard):
        if self.directory is None:
            raise ValueError("Streamed prepared directory is closed")
        name = f"targets-{shard:03d}.rgb"
        expected = self.frame_bytes * min(VIEWS_PER_SHARD, self.count - shard * VIEWS_PER_SHARD)
        with regular_file(self.directory, name) as (stream, size):
            if size != expected or not 0 < size <= v1.BUNDLE_LIMIT:
                raise ValueError(f"Unexpected target shard length: {name}")
            yield stream

    def __getitem__(self, index):
        if type(index) is not int or not 0 <= index < self.count:
            raise IndexError("Prepared view index outside the descriptor")
        shard, slot = divmod(index, VIEWS_PER_SHARD)
        with self.open_shard(shard) as stream:
            stream.seek(slot * self.frame_bytes)
            payload = stream.read(self.frame_bytes)
        if (len(payload) != self.frame_bytes or
                sha256(payload).digest() != self.hashes[index * 32:(index + 1) * 32]):
            raise ValueError(f"Prepared RGB target differs at view index {index}")
        return np.frombuffer(payload, dtype=np.uint8).reshape(self.height, self.width, 3)

    def validate_all(self):
        for index in range(self.count):
            self[index]


@contextmanager
def open_prepared(descriptor_path, descriptor_sha256, prepared_directory):
    """Keep the source directory open throughout validation, training, and publication."""
    raw = preview.read_verified(descriptor_path, descriptor_sha256, preview.DESCRIPTOR_LIMIT * 2)
    descriptor = json.loads(raw, object_pairs_hook=preview.unique_object)
    v1.validate_descriptor(descriptor, streamed=True)
    identity = v1.training_identity(descriptor, descriptor_sha256)
    directory = os.open(prepared_directory, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    targets = None
    try:
        raw_manifest = verified_member(directory, "manifest.json", descriptor["prepared_sha256"], preview.DESCRIPTOR_LIMIT)
        manifest = json.loads(raw_manifest, object_pairs_hook=preview.unique_object)
        preview.require_fields(manifest, ("version", "format", "geometry_sha256", "target_index_sha256"), "storage manifest")
        if type(manifest["version"]) is not int or manifest["version"] != 1 or manifest["format"] != FORMAT:
            raise ValueError("Unsupported streamed target format")
        views = len(descriptor["views"])
        data = verified_member(directory, "geometry.npz", manifest["geometry_sha256"], v1.BUNDLE_LIMIT)
        arrays = read_geometry(data, views)
        del data
        for index in range(views):
            preview.validate_descriptor(v1.preview_descriptor(descriptor, identity, descriptor["prepared_sha256"],
                                                              arrays, index))
        hashes = verified_member(directory, "target-index.bin", manifest["target_index_sha256"], 32 * views)
        targets = Targets(directory, descriptor, hashes)
        arrays["targets"] = targets
        yield descriptor, arrays
    finally:
        if targets is not None:
            targets.directory = None
        os.close(directory)


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--descriptor", type=Path, required=True)
    cli.add_argument("--descriptor-sha256", required=True)
    cli.add_argument("--prepared", type=Path, required=True, help="Directory containing the v2 storage manifest and shards")
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--validate-only", action="store_true")
    mode.add_argument("--out", type=Path)
    cli.add_argument("--steps", type=int)
    cli.add_argument("--resume", type=Path)
    cli.add_argument("--resume-sha256")
    cli.add_argument("--preview-camera")
    args = cli.parse_args(argv)
    if (args.resume is None) != (args.resume_sha256 is None):
        cli.error("--resume and --resume-sha256 must be provided together")
    if args.validate_only and (args.steps is not None or args.preview_camera is not None):
        cli.error("--steps and --preview-camera require --out")
    if args.out is not None and (args.steps is None or not 0 < args.steps <= v1.MAX_STEPS):
        cli.error(f"--out requires --steps between 1 and {v1.MAX_STEPS}")

    try:
        if args.out is not None:
            if os.path.lexists(args.out):
                raise FileExistsError(f"Output path already exists: {args.out}")
            if not args.out.parent.is_dir():
                raise FileNotFoundError(f"Output parent does not exist: {args.out.parent}")
        with (open_prepared(args.descriptor, args.descriptor_sha256, args.prepared) as (descriptor, arrays),
              TemporaryDirectory() as folder):
            identity = v1.training_identity(descriptor, args.descriptor_sha256)
            names = [v["id"] for v in descriptor["views"]]
            camera = descriptor["sampler_order"][0] if args.preview_camera is None else names.index(args.preview_camera)
            start = 0
            resume = None
            if args.resume is not None:
                resume = Path(folder) / "resume.splat"
                header = v1.load_resume(args.resume, args.resume_sha256, descriptor, args.descriptor_sha256, resume)
                start = header["steps"]
            receipt = dict(version=descriptor["version"], status="PASS", mode="validation" if args.validate_only else "training",
                           identity=identity, backend=descriptor["backend"], protocol_sha256=descriptor["protocol_sha256"],
                           prepared_sha256=descriptor["prepared_sha256"], seed=descriptor["seed"],
                           training_views=len(names), start_step=start,
                           target_validation="all_views" if args.validate_only else "consumed_views")
            if descriptor["version"] in (3, 4):
                receipt["training_descriptor_sha256"] = args.descriptor_sha256
            if args.resume_sha256:
                receipt["resume_sha256"] = args.resume_sha256
            if args.validate_only:
                arrays["targets"].validate_all()
            else:
                if start + args.steps > v1.MAX_STEPS:
                    raise ValueError(f"Resumed run would exceed the {v1.MAX_STEPS}-step limit")
                session, metrics = v1.train(descriptor, identity, arrays, args.steps, resume)
                receipt.update(metrics)
                v1.publish(args.out, descriptor, identity, arrays, session, receipt, camera)
    except (FloatingPointError, ImportError, OSError, ValueError, RuntimeError, MemoryError) as error:
        print(f"Streamed prepared training failed: {error}", file=sys.stderr)
        return 1
    print(json.dumps(receipt, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
