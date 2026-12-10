"""Export authenticated SH0 checkpoint parameters as a binary little-endian PLY."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from mlx_gs.prepared_train import sync_directory, write_json
from mlx_gs.preview_checkpoint import load_preview


FIELDS = ("x", "y", "z", "nx", "ny", "nz", "f_dc_0", "f_dc_1", "f_dc_2",
          "opacity", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3")


def write_ply(path, population, params):
    """Write one float32 vertex per row in the existing SH0 viewer layout."""
    vertices = np.zeros((population, len(FIELDS)), dtype="<f4")
    vertices[:, :3] = params["means"]
    vertices[:, 6:9] = params["sh_coeffs"][:, 0, :]
    vertices[:, 9:10] = params["opacities"]
    vertices[:, 10:13] = params["scales"]
    vertices[:, 13:17] = params["quaternions"]
    header = ("ply\nformat binary_little_endian 1.0\n"
              f"element vertex {population}\n"
              + "".join(f"property float {name}\n" for name in FIELDS)
              + "end_header\n").encode("ascii")
    payload = memoryview(vertices).cast("B")
    digest = sha256(header)
    digest.update(payload)
    with path.open("xb") as stream:
        stream.write(header)
        stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())
    return digest.hexdigest(), len(header) + payload.nbytes


def export(out, descriptor_path, descriptor_sha256, checkpoint):
    if os.path.lexists(out):
        raise FileExistsError(f"Output path already exists: {out}")
    descriptor, header, params = load_preview(descriptor_path, descriptor_sha256, checkpoint)
    with TemporaryDirectory(prefix=".splat-checkpoint-ply-", dir=out.parent) as folder:
        stage = Path(folder)
        ply = stage / "model.ply"
        ply_sha256, ply_bytes = write_ply(ply, header["population"], params)
        receipt = dict(version=1, status="PASS", encoding="binary_little_endian", sh_degree=0,
                       checkpoint_sha256=descriptor["checkpoint_sha256"], descriptor_sha256=descriptor_sha256,
                       identity=header["identity"], population=header["population"], step=header["steps"],
                       ply_sha256=ply_sha256, ply_bytes=ply_bytes)
        staged_receipt = stage / "receipt.json"
        write_json(staged_receipt, receipt)
        out.mkdir()
        os.link(ply, out / ply.name)
        sync_directory(out)
        sync_directory(out.parent)
        marker = out / staged_receipt.name
        os.link(staged_receipt, marker)
        try:
            sync_directory(out)
        except OSError:
            marker.unlink()
            raise
    return receipt


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--descriptor", type=Path, required=True)
    parser.add_argument("--descriptor-sha256", required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        receipt = export(args.out, args.descriptor, args.descriptor_sha256, args.checkpoint)
    except (OSError, ValueError) as error:
        parser.exit(1, f"Checkpoint PLY export failed: {error}\n")
    print(json.dumps(receipt, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
