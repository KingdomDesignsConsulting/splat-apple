"""Train or resume a bounded prepared SH0 run on Apple Silicon."""

import argparse
from hashlib import sha256
from io import BytesIO
import json
import math
import os
from pathlib import Path
import platform
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
from types import SimpleNamespace
from zipfile import BadZipFile, ZIP_STORED, ZipFile

import numpy as np

from mlx_gs import preview_checkpoint as preview
from mlx_gs.training import directional_identity, keyfix_identity
from mlx_gs.training import practical_checkpoint as codec


BACKEND = "deterministic-sh0-v1"
MAX_STEPS = 600
MAX_VIEWS = 255
BUNDLE_LIMIT = 64 * 2**20
MEMORY_LIMIT = 13 * 2**30
POLICY = dict(interval=120, growth=128, min_points=128, max_points=6144, prune_opacity=.02, split_scale=.075)
ARRAY_DTYPES = {name: np.dtype("<f4") for name in (*codec.FIELDS, "W2C")}
ARRAY_DTYPES.update(intrinsics=np.dtype("<f8"), targets=np.dtype("u1"))


def validate_descriptor(descriptor, *, streamed=False):
    preview.require_fields(descriptor, ("version", "backend", "prepared_sha256", "protocol_sha256", "size",
                                        "seed", "views", "sampler_order"), "training descriptor")
    preview_format(descriptor)
    if descriptor["version"] not in ((2, 3, 4) if streamed else (1,)):
        raise ValueError("Training descriptor version does not match the prepared storage format")
    for key in ("prepared_sha256", "protocol_sha256"):
        value = descriptor[key]
        if not isinstance(value, str) or preview.SHA256.fullmatch(value) is None:
            raise ValueError(f"Expected a lowercase SHA-256 digest for {key}")
    seed, size, views, order = (descriptor[key] for key in ("seed", "size", "views", "sampler_order"))
    if type(seed) is not int or not 0 <= seed < 2**63:
        raise ValueError("Expected a bounded integer seed")
    if (type(size) is not list or len(size) != 2 or
            any(type(side) is not int or not 0 < side <= preview.MAX_SIDE for side in size)):
        raise ValueError("Training dimensions exceed the prepared-run bounds")
    if type(views) is not list or not 0 < len(views) <= MAX_VIEWS:
        raise ValueError("Unexpected number of prepared training views")
    names = set()
    for view in views:
        preview.require_fields(view, ("id", "role"), "training view")
        name = view["id"]
        if (not isinstance(name, str) or not 0 < len(name) <= 128 or not name.isprintable() or
                name in names or view["role"] != "train"):
            raise ValueError("Expected unique prepared training-only view IDs")
        names.add(name)
    if (type(order) is not list or len(order) != len(views) or any(type(index) is not int for index in order)
            or sorted(order) != list(range(len(views)))):
        raise ValueError("Sampler order must be a permutation of the prepared training view indices")


def preview_format(descriptor):
    """Each permitted training descriptor/backend pair has one publication renderer."""
    version, backend = descriptor["version"], descriptor["backend"]
    if type(version) is int:
        if version in (1, 2) and backend == BACKEND:
            return 1, preview.RENDERER
        if (version, backend) in ((3, keyfix_identity.BACKEND), (4, directional_identity.BACKEND)):
            return 2, preview.KEYFIX_RENDERER
    raise ValueError("Unsupported training descriptor version or backend")


def training_identity(descriptor, descriptor_sha256):
    _, renderer = preview_format(descriptor)
    if descriptor["backend"] == directional_identity.BACKEND:
        return directional_identity.checkpoint_identity(descriptor_sha256)
    return keyfix_identity.checkpoint_identity(descriptor_sha256) if renderer == preview.KEYFIX_RENDERER else descriptor_sha256


def preview_descriptor(descriptor, identity, checkpoint_sha256, arrays, index):
    version, renderer = preview_format(descriptor)
    if descriptor["backend"] == directional_identity.BACKEND:
        directional_identity.require_identity(identity)
    elif renderer == preview.KEYFIX_RENDERER:
        keyfix_identity.require_identity(identity)
    return dict(version=version, renderer=renderer, checkpoint_sha256=checkpoint_sha256, identity=identity,
                provenance={key: descriptor[key] for key in ("protocol_sha256", "prepared_sha256")},
                camera=dict(**descriptor["views"][index], size=descriptor["size"],
                            intrinsics=arrays["intrinsics"][index].tolist(), w2c=arrays["W2C"][index].tolist()))


def checked_arrays(data, descriptor):
    """Decode only stored C-order arrays whose declared layout is already bounded."""
    width, height = descriptor["size"]
    views = len(descriptor["views"])
    shapes = dict(W2C=(views, 4, 4), intrinsics=(views, 4), targets=(views, height, width, 3))
    arrays = {}
    with ZipFile(BytesIO(data)) as bundle:
        members = bundle.infolist()
        if (len(members) != len(ARRAY_DTYPES) or {m.filename for m in members} !=
                {key + ".npy" for key in ARRAY_DTYPES} or
                any(m.compress_type != ZIP_STORED or m.file_size != m.compress_size for m in members)):
            raise ValueError("Prepared bundle requires exactly eight uncompressed NumPy arrays")
        for key, dtype in ARRAY_DTYPES.items():
            name = key + ".npy"
            with bundle.open(name) as stream:
                if np.lib.format.read_magic(stream) != (1, 0):
                    raise ValueError(f"Unsupported NumPy array version: {key}")
                shape, fortran, wire_dtype = np.lib.format.read_array_header_1_0(stream)
                if key == "means":
                    if not shape or not POLICY["min_points"] <= shape[0] <= POLICY["max_points"]:
                        raise ValueError("Initial population must be between 128 and 6144")
                    shapes.update({field: (shape[0], *tail) for field, tail in zip(codec.FIELDS, codec.SHAPES)})
                if shape != shapes[key] or fortran or wire_dtype != dtype:
                    raise ValueError(f"Unexpected prepared array layout: {key}")
                length = math.prod(shape) * dtype.itemsize
                if length > BUNDLE_LIMIT or bundle.getinfo(name).file_size != stream.tell() + length:
                    raise ValueError(f"Unexpected prepared array byte length: {key}")
                payload = stream.read(length)
                if len(payload) != length:
                    raise ValueError(f"Truncated prepared array: {key}")
            arrays[key] = np.frombuffer(payload, dtype=dtype).reshape(shape)
            if key != "targets" and not np.isfinite(arrays[key]).all():
                raise ValueError(f"Nonfinite prepared array: {key}")
    return arrays


def load_prepared(descriptor_path, descriptor_sha256, prepared_path):
    """Authenticate both inputs and validate every prepared training camera on CPU."""
    specification = preview.read_verified(descriptor_path, descriptor_sha256, preview.DESCRIPTOR_LIMIT * 2)
    descriptor = json.loads(specification, object_pairs_hook=preview.unique_object)
    validate_descriptor(descriptor)
    data = preview.read_verified(prepared_path, descriptor["prepared_sha256"], BUNDLE_LIMIT)
    try:
        arrays = checked_arrays(data, descriptor)
    except (BadZipFile, EOFError) as error:
        raise ValueError(f"Invalid prepared NumPy bundle: {error}") from error
    for index in range(len(descriptor["views"])):
        preview.validate_descriptor(preview_descriptor(descriptor, descriptor_sha256, descriptor["prepared_sha256"],
                                                       arrays, index))
    return descriptor, arrays


def load_resume(resume_path, resume_sha256, descriptor, descriptor_sha256, snapshot_path):
    """Load authenticated v2 bytes from the same descriptor and runtime contract."""
    data = preview.read_verified(resume_path, resume_sha256, preview.CHECKPOINT_LIMIT)
    with snapshot_path.open("xb") as stream:
        stream.write(data)
    header, _ = codec.load(snapshot_path, training_identity(descriptor, descriptor_sha256))
    runtime = header["runtime"]
    preview.require_fields(runtime, ("policy", "sampler_order", "seed", "next_id", "edits", "rng"), "resume runtime")
    if (not 0 < header["steps"] <= MAX_STEPS or
            not POLICY["min_points"] <= header["population"] <= POLICY["max_points"] or
            type(runtime["seed"]) is not int or runtime["seed"] != descriptor["seed"] or
            type(runtime["sampler_order"]) is not list or any(type(i) is not int for i in runtime["sampler_order"]) or
            runtime["sampler_order"] != descriptor["sampler_order"] or
            runtime["policy"] != POLICY or type(runtime["edits"]) is not int or
            not 0 <= runtime["edits"] <= header["steps"] // POLICY["interval"]):
        raise ValueError("Resume checkpoint does not match the prepared seed, sampler, policy or step bounds")
    rng = np.random.PCG64(0)
    try:
        rng.state = runtime["rng"]
    except (KeyError, TypeError, ValueError, OverflowError) as error:
        raise ValueError("Invalid resume random state") from error
    return header


def train(descriptor, identity, arrays, steps, resume):
    if platform.system() != "Darwin" or platform.machine() != "arm64":
        raise RuntimeError("Prepared training requires Apple Silicon")
    _, renderer = preview_format(descriptor)
    if descriptor["backend"] == directional_identity.BACKEND:
        from mlx_gs.training.deterministic_shape_directional import DirectionalShapeSession as session_class
    elif renderer == preview.KEYFIX_RENDERER:
        from mlx_gs.training.deterministic_shape_keyfix import KeyfixShapeSession as session_class
    else:
        from mlx_gs.training.deterministic_shape import DeterministicShapeSession as session_class
    return train_with_session(descriptor, identity, arrays, steps, resume, session_class, renderer)


def train_with_session(descriptor, identity, arrays, steps, resume, session_class, renderer):
    import mlx.core as mx
    from mlx_gs.training.practical_session import PopulationPolicy

    width, height = descriptor["size"]
    order = descriptor["sampler_order"]
    events = []
    views = []
    tick = perf_counter()
    previous_cache_limit = mx.set_cache_limit(6 * 2**30)
    try:
        with mx.stream(mx.gpu):
            cameras = [SimpleNamespace(W=width, H=height, W2C=mx.array(pose), fx=float(k[0]), fy=float(k[1]),
                                       cx=float(k[2]), cy=float(k[3]))
                       for pose, k in zip(arrays["W2C"], arrays["intrinsics"], strict=True)]
            session = (session_class.load(resume, identity) if resume else session_class(
                {name: mx.array(arrays[name]) for name in codec.FIELDS}, identity,
                PopulationPolicy(**POLICY), order, descriptor["seed"]))
            start = session.steps
            for step in range(start, start + steps):
                index = session.next_view()
                if index != order[step % len(order)]:
                    raise RuntimeError("Session departed from the prepared sampler")
                camera = cameras[index]
                means = session.params["means"]
                # Match the frozen projection's depth arithmetic before the tile sort.
                homogeneous = mx.concatenate([means, mx.ones((means.shape[0], 1))], axis=1)
                depths = (camera.W2C @ homogeneous.T).T[:, 2]
                preview.check_depth_quantization(depths, depths > 0.01, xp=mx, renderer=renderer)
                target = mx.array(arrays["targets"][index].astype(np.float32) / np.float32(255))
                loss, _, _ = session.step(target, camera)
                loss_value = float(loss.item())
                if session.steps != step + 1 or not math.isfinite(loss_value):
                    raise RuntimeError("Training step failed to produce a finite contiguous state")
                if mx.get_active_memory() + mx.get_cache_memory() > MEMORY_LIMIT:
                    raise MemoryError("Training exceeded the 13 GiB MLX live and cache limit")
                if session.last_edit and session.last_edit["step"] == session.steps:
                    events.append(session.last_edit)
                views.append(index)
    finally:
        mx.set_cache_limit(previous_cache_limit)
    elapsed = perf_counter() - tick
    return session, dict(start_step=start, step=session.steps, population=len(session.ids), edits=session.edits,
                         events=events, view_indices=views, last_loss=loss_value, training_seconds=elapsed)


def write_json(path, value):
    with path.open("xb") as stream:
        stream.write((json.dumps(value, sort_keys=True, allow_nan=False) + "\n").encode())
        stream.flush()
        os.fsync(stream.fileno())
    return sha256(path.read_bytes()).hexdigest()


def sync_directory(directory):
    fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def publish(out, descriptor, identity, arrays, session, receipt, camera_index):
    """Stage the verified checkpoint and preview descriptor, publishing the receipt last."""
    with TemporaryDirectory(prefix=".splat-prepared-train-", dir=out.parent) as folder:
        stage = Path(folder)
        model = stage / "model.splat"
        session.save(model)
        model_sha256 = sha256(model.read_bytes()).hexdigest()
        spec = preview_descriptor(descriptor, identity, model_sha256, arrays, camera_index)
        spec_sha256 = write_json(stage / "preview.json", spec)
        _, header, params = preview.load_preview(stage / "preview.json", spec_sha256, model)
        if header["steps"] != receipt["step"] or header["population"] != receipt["population"]:
            raise RuntimeError("Staged checkpoint does not match the live run")
        frame, render = preview.render_frame(spec, params)
        receipt.update(checkpoint_sha256=model_sha256, preview_descriptor_sha256=spec_sha256,
                       preview_camera_id=spec["camera"]["id"], preview_frame_sha256=sha256(frame.tobytes()).hexdigest(),
                       preview_interactions=render["interactions"])
        write_json(stage / "receipt.json", receipt)
        out.mkdir()
        for name in ("model.splat", "preview.json"):
            os.link(stage / name, out / name)
        sync_directory(out)
        sync_directory(out.parent)
        marker = out / "receipt.json"
        os.link(stage / marker.name, marker)
        try:
            sync_directory(out)
        except OSError:
            marker.unlink()
            raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--descriptor", type=Path, required=True)
    parser.add_argument("--descriptor-sha256", required=True)
    parser.add_argument("--prepared", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--validate-only", action="store_true")
    mode.add_argument("--out", type=Path)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--resume-sha256")
    parser.add_argument("--preview-camera")
    args = parser.parse_args(argv)
    if (args.resume is None) != (args.resume_sha256 is None):
        parser.error("--resume and --resume-sha256 must be provided together")
    if args.validate_only and (args.steps is not None or args.preview_camera is not None):
        parser.error("--steps and --preview-camera require --out")
    if args.out is not None and not (args.steps is not None and 0 < args.steps <= MAX_STEPS):
        parser.error(f"--out requires --steps between 1 and {MAX_STEPS}")
    try:
        if args.out is not None:
            if os.path.lexists(args.out):
                raise FileExistsError(f"Output path already exists: {args.out}")
            if not args.out.parent.is_dir():
                raise FileNotFoundError(f"Output parent does not exist: {args.out.parent}")
        identity = args.descriptor_sha256
        descriptor, arrays = load_prepared(args.descriptor, identity, args.prepared)
        camera_index = descriptor["sampler_order"][0]
        if args.preview_camera is not None:
            names = [view["id"] for view in descriptor["views"]]
            if args.preview_camera not in names:
                raise ValueError("Preview camera is not in the prepared training cohort")
            camera_index = names.index(args.preview_camera)
        with TemporaryDirectory(prefix="splat-prepared-input-") as folder:
            resume = None
            start = 0
            if args.resume is not None:
                resume = Path(folder) / "resume.splat"
                header = load_resume(args.resume, args.resume_sha256, descriptor, identity, resume)
                start = header["steps"]
            receipt = dict(version=1, status="PASS", mode="validation" if args.validate_only else "training",
                           identity=identity, backend=descriptor["backend"], prepared_sha256=descriptor["prepared_sha256"],
                           protocol_sha256=descriptor["protocol_sha256"], seed=descriptor["seed"],
                           training_views=len(descriptor["views"]), start_step=start)
            if args.resume_sha256 is not None:
                receipt["resume_sha256"] = args.resume_sha256
            if args.out is not None:
                if start + args.steps > MAX_STEPS:
                    raise ValueError(f"Resumed run would exceed the {MAX_STEPS}-step limit")
                session, metrics = train(descriptor, identity, arrays, args.steps, resume)
                receipt.update(metrics)
                publish(args.out, descriptor, identity, arrays, session, receipt, camera_index)
    except (FloatingPointError, ImportError, OSError, ValueError, RuntimeError, MemoryError) as error:
        print(f"Prepared training failed: {error}", file=sys.stderr)
        return 1
    print(json.dumps(receipt, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
