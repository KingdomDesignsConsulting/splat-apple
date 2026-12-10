"""Validate and render a prepared camera from a version-2 SH0 checkpoint."""

import argparse
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import platform
import re
import stat
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
from types import SimpleNamespace

import numpy as np

from mlx_gs.training import directional_identity, keyfix_identity
from mlx_gs.training import practical_checkpoint as codec


RENDERER = "bounded-sh0-v1"
KEYFIX_RENDERER = "bounded-sh0-keyfix-v2"
DESCRIPTOR_LIMIT = 16_384
MAX_SIDE = 1024
MAX_LIVE_CACHE = 13 * 2**30
MAX_FLOAT32 = float(np.finfo(np.float32).max)
CHECKPOINT_LIMIT = (len(codec.MAGIC) + 4 + 32 + codec.MAX_HEADER
                    + sum(math.prod(shape) * dtype.itemsize
                          for shape, dtype in codec.layout(codec.MAX_ROWS).values()))
SHA256 = re.compile(r"[0-9a-f]{64}")


def read_verified(path, expected, limit):
    if not isinstance(expected, str) or SHA256.fullmatch(expected) is None:
        raise ValueError("Expected a lowercase SHA-256 digest")
    flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
    with os.fdopen(os.open(path, flags), "rb") as stream:
        info = os.fstat(stream.fileno())
        if not stat.S_ISREG(info.st_mode) or not 0 < info.st_size <= limit:
            raise ValueError(f"Not a bounded regular file: {path}")
        data = stream.read(limit + 1)
    if len(data) > limit or sha256(data).hexdigest() != expected:
        raise ValueError(f"SHA-256 mismatch: {path}")
    return data


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate descriptor field {key!r}")
        result[key] = value
    return result


def require_fields(value, names, label):
    if type(value) is not dict or set(value) != set(names):
        raise ValueError(f"Invalid {label} fields")


def finite_number(value):
    return type(value) in (int, float) and -MAX_FLOAT32 <= value <= MAX_FLOAT32


def validate_descriptor(descriptor):
    require_fields(descriptor, ("version", "renderer", "checkpoint_sha256", "identity", "provenance", "camera"),
                   "descriptor")
    version, renderer = descriptor["version"], descriptor["renderer"]
    if type(version) is not int or (version, renderer) not in ((1, RENDERER), (2, KEYFIX_RENDERER)):
        raise ValueError("Unsupported preview descriptor version or renderer")
    identity = descriptor["identity"]
    if not isinstance(identity, str) or not 0 < len(identity) <= 512 or not identity.isprintable():
        raise ValueError("Invalid expected checkpoint identity")
    for backend_identity in (keyfix_identity, directional_identity):
        if identity.startswith(backend_identity.BACKEND + ":"):
            backend_identity.require_identity(identity)
            if renderer != KEYFIX_RENDERER:
                raise ValueError("Corrected training checkpoint requires its corrected preview renderer")
            break
    provenance = descriptor["provenance"]
    require_fields(provenance, ("protocol_sha256", "prepared_sha256"), "provenance")
    if any(not isinstance(digest, str) or SHA256.fullmatch(digest) is None
           for digest in [descriptor["checkpoint_sha256"], *provenance.values()]):
        raise ValueError("Invalid checkpoint or provenance SHA-256 digest")

    camera = descriptor["camera"]
    require_fields(camera, ("id", "role", "size", "intrinsics", "w2c"), "camera")
    name, role = camera["id"], camera["role"]
    if not isinstance(name, str) or not 0 < len(name) <= 128 or not name.isprintable() or role not in ("train", "dev"):
        raise ValueError("Expected a named training or development camera")
    size, intrinsics, pose = (camera[key] for key in ("size", "intrinsics", "w2c"))
    if (type(size) is not list or len(size) != 2 or
            any(type(side) is not int or not 0 < side <= MAX_SIDE for side in size)):
        raise ValueError("Camera dimensions exceed the preview bounds")
    if (type(intrinsics) is not list or len(intrinsics) != 4 or not all(map(finite_number, intrinsics)) or
            any(np.float32(focal) <= 0 for focal in intrinsics[:2])):
        raise ValueError("Expected finite raster intrinsics with positive focal lengths")
    if (type(pose) is not list or len(pose) != 4 or
            any(type(row) is not list or len(row) != 4 or not all(map(finite_number, row)) for row in pose) or
            pose[3] != [0, 0, 0, 1]):
        raise ValueError("Expected a finite 4x4 affine world-to-camera pose")
    rotation = np.asarray(pose, dtype=np.float64)[:3, :3]
    if (not np.allclose(rotation @ rotation.T, np.eye(3), rtol=0, atol=1e-5)
            or not math.isclose(np.linalg.det(rotation), 1.0, rel_tol=0, abs_tol=1e-5)):
        raise ValueError("Expected a proper world-to-camera rotation")


def load_preview(descriptor_path, descriptor_sha256, checkpoint_path):
    """Authenticate inputs and return the descriptor, header and five CPU parameter arrays."""
    specification = read_verified(descriptor_path, descriptor_sha256, DESCRIPTOR_LIMIT)
    descriptor = json.loads(specification, object_pairs_hook=unique_object)
    validate_descriptor(descriptor)
    checkpoint = read_verified(checkpoint_path, descriptor["checkpoint_sha256"], CHECKPOINT_LIMIT)
    # The existing codec opens by path. Give it the verified immutable snapshot,
    # even if the caller's file changes since the read.
    with TemporaryDirectory(prefix="splat-preview-checkpoint-") as folder:
        snapshot = Path(folder) / "verified.splat"
        snapshot.write_bytes(checkpoint)
        header, arrays = codec.load(snapshot, descriptor["identity"])
    return descriptor, header, {key: arrays["parameter_" + key] for key in codec.FIELDS}


def check_depth_quantization(depths, visible, *, xp, renderer=RENDERER):
    """Require a finite depth interval and enforce the selected packing rule."""
    if renderer not in (RENDERER, KEYFIX_RENDERER):
        raise ValueError("Unsupported preview renderer")
    if not bool(xp.all(xp.isfinite(depths)).item()):
        raise ValueError("Projected depths are nonfinite")
    if not bool(xp.any(visible).item()):
        return
    lower, upper = xp.min(depths), xp.max(depths)
    span = upper - lower
    if not bool(xp.isfinite(span).item()):
        raise ValueError("Projected depth span is nonfinite")
    if renderer == KEYFIX_RENDERER:
        return  # The corrected planner saturates the integer depth before packing.
    farthest = xp.max(xp.where(visible, depths, -float("inf")))
    # Use the same float32 intermediates and rounded multiplier as tile_plan.
    epsilon = xp.array(1e-6, dtype=xp.float32)
    multiplier = xp.array(0xFFFFFFFF, dtype=xp.float32)
    bound = (farthest - lower) / (span + epsilon) * multiplier
    if not 0 <= float(bound.item()) < 2**32:
        raise ValueError("Legacy packed depth key exceeds its preview bounds for this camera")


def render_frame(descriptor, params):
    """Render one authenticated prepared camera using its named bounded tile planner."""
    if platform.system() != "Darwin" or platform.machine() != "arm64":
        raise RuntimeError("Metal preview requires Apple Silicon")
    import mlx.core as mx

    from mlx_gs.renderer.projected_metal import composite
    from mlx_gs.training.bounded_tiles import TILE_SIZE
    from mlx_gs.training.differentiable import inverse, project

    if descriptor["renderer"] == KEYFIX_RENDERER:
        from mlx_gs.training.bounded_tiles_keyfix import tile_plan
    else:
        from mlx_gs.training.bounded_tiles import tile_plan

    spec = descriptor["camera"]
    width, height = spec["size"]
    fx, fy, cx, cy = map(float, spec["intrinsics"])
    start = perf_counter()
    with mx.stream(mx.gpu):
        camera = SimpleNamespace(W=width, H=height, W2C=mx.array(spec["w2c"], dtype=mx.float32),
                                 fx=fx, fy=fy, cx=cx, cy=cy)
        params = {name: mx.array(value) for name, value in params.items()}
        means, covariances, radii, visible, depths, colors = project(params, camera)
        conics = inverse(covariances)
        extents = (mx.abs(means) + radii[:, None]) / TILE_SIZE
        valid = mx.all(extents < 2**31) & mx.all(mx.isfinite(conics)) & mx.all(mx.isfinite(radii))
        valid = valid & mx.all(mx.isfinite(covariances)) & mx.all(mx.isfinite(colors))
        if not bool(valid.item()):
            raise ValueError("Projection exceeds finite raster coordinate bounds")
        check_depth_quantization(depths, visible, xp=mx, renderer=descriptor["renderer"])
        ids, offsets = tile_plan(means, radii, visible, depths, height, width)
        rgb = composite(means, conics, mx.sigmoid(params["opacities"]), colors, ids, offsets,
                        mx.zeros((3,), dtype=mx.float32), height, width, TILE_SIZE)
        frame = np.asarray(rgb)
    seconds = perf_counter() - start
    memory = dict(active_bytes=mx.get_active_memory(), cache_bytes=mx.get_cache_memory(),
                  peak_bytes=mx.get_peak_memory())
    if memory["active_bytes"] + memory["cache_bytes"] > MAX_LIVE_CACHE:
        raise MemoryError("Preview exceeded the 13 GiB MLX live and cache limit")
    if frame.shape != (height, width, 3) or frame.dtype != np.float32 or not np.isfinite(frame).all():
        raise ValueError("Renderer returned an invalid frame")
    info = mx.device_info()
    return frame, dict(interactions=ids.size, seconds=seconds, memory=memory,
                       device=str(info.get("device_name", "Apple Silicon")))


def sync_directory(directory):
    fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def publish(out, frame, receipt):
    """Write the completion receipt last into a newly created output directory."""
    from PIL import Image

    pixels = (np.clip(frame, 0, 1) * 255).astype(np.uint8)
    with TemporaryDirectory(prefix=".splat-preview-", dir=out.parent) as folder:
        png = Path(folder) / "preview.png"
        complete = Path(folder) / "receipt.json"
        with png.open("w+b") as stream:
            Image.fromarray(pixels).save(stream, format="PNG")
            stream.flush()
            os.fsync(stream.fileno())
            stream.seek(0)
            receipt["png_sha256"] = sha256(stream.read()).hexdigest()
        with complete.open("w", encoding="utf-8") as stream:
            json.dump(receipt, stream, sort_keys=True, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        out.mkdir()
        os.link(png, out / png.name)
        sync_directory(out)
        sync_directory(out.parent)
        marker = out / complete.name
        os.link(complete, marker)
        try:
            sync_directory(out)
        except OSError:
            marker.unlink()
            raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--descriptor", type=Path, required=True)
    parser.add_argument("--descriptor-sha256", required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--validate-only", action="store_true")
    mode.add_argument("--out", type=Path)
    args = parser.parse_args(argv)
    try:
        if args.out is not None:
            if os.path.lexists(args.out):
                raise FileExistsError(f"Output path already exists: {args.out}")
            if not args.out.parent.is_dir():
                raise FileNotFoundError(f"Output parent does not exist: {args.out.parent}")
        descriptor, header, params = load_preview(args.descriptor, args.descriptor_sha256, args.checkpoint)
        camera = descriptor["camera"]
        receipt = dict(version=descriptor["version"], status="PASS", mode="validation" if args.validate_only else "preview",
                       descriptor_sha256=args.descriptor_sha256, checkpoint_sha256=descriptor["checkpoint_sha256"],
                       identity=header["identity"], camera_id=camera["id"], role=camera["role"], size=camera["size"],
                       step=header["steps"], population=header["population"], renderer=descriptor["renderer"],
                       provenance=descriptor["provenance"])
        if args.out is not None:
            frame, diagnostics = render_frame(descriptor, params)
            receipt.update(frame_sha256=sha256(frame.tobytes()).hexdigest(), render=diagnostics)
            publish(args.out, frame, receipt)
    except (ImportError, OSError, ValueError, RuntimeError, MemoryError) as error:
        print(f"Preview failed: {error}", file=sys.stderr)
        return 1
    print(json.dumps(receipt, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
