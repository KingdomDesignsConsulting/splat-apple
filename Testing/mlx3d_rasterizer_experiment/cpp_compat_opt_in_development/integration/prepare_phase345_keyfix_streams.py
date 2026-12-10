"""Prepare training-only descriptors, reusing the exact Phase 341 Kitchen storage."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

from qualification_common import ROOT, digest

sys.path.insert(0, str(ROOT))
from mlx_gs import prepared_train_streamed as streamed
from mlx_gs import preview_checkpoint as preview
from mlx_gs.training.keyfix_identity import BACKEND
from phase291_320.phase343_keyfix_contract import fixture


def write_json(path, data):
    with path.open("xb") as stream:
        stream.write((json.dumps(data, sort_keys=True, separators=(",", ":")) + "\n").encode())


def spill(folder):
    params, _, _ = fixture("even-spill")
    for name, value in params.items():
        params[name] = np.concatenate([value, np.repeat(value[0:1], 126, axis=0)])
    params["means"][2:] = [8, 8, 16]
    params["opacities"][2:] = -32
    params["scales"][2:] = -7
    params["quaternions"][2:] = [1, 0, 0, 0]
    params["sh_coeffs"][2:] = 0
    params["W2C"] = np.repeat(np.eye(4, dtype="<f4")[None], 2, axis=0)
    params["intrinsics"] = np.repeat(np.array([[16, 16, 0, 0]], dtype="<f8"), 2, axis=0)
    folder.mkdir()
    np.savez(folder / "geometry.npz", **params)
    pixels = np.random.default_rng(345).integers(5, 64, size=(2,16,32,3), dtype=np.uint8)
    (folder / "targets-000.rgb").write_bytes(pixels.tobytes())
    (folder / "target-index.bin").write_bytes(b"".join(sha256(view.tobytes()).digest() for view in pixels))
    write_json(folder / "manifest.json", dict(version=1, format=streamed.FORMAT,
               geometry_sha256=digest(folder / "geometry.npz"), target_index_sha256=digest(folder / "target-index.bin")))
    return dict(size=[32,16], seed=345, sampler_order=[1,0],
                views=[dict(id=f"train-{i:04d}", role="train") for i in range(2)],
                protocol_sha256=sha256(b"splat-apple-phase345-even-spill-v1").hexdigest(),
                prepared_sha256=digest(folder / "manifest.json"))


def validate_all(path, storage):
    with streamed.open_prepared(path, digest(path), storage) as (_, arrays):
        arrays["targets"].validate_all()


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--kitchen", required=True, type=Path)
    cli.add_argument("--out", required=True, type=Path)
    args = cli.parse_args()
    fixture_readback = json.loads((Path(__file__).parent / "phase291_320/phase341_streamed_fixture_readback.json").read_text())
    original = args.kitchen / "descriptor.json"
    if (digest(original) != fixture_readback["descriptor_sha256"] or
            digest(args.kitchen / "receipt.json") != fixture_readback["fixture_receipt_sha256"]):
        raise ValueError("Original Kitchen descriptor or fixture receipt differs")
    args.out.mkdir()
    spec = json.loads(original.read_bytes())
    if spec["prepared_sha256"] != digest(args.kitchen / "prepared/manifest.json"):
        raise ValueError("Kitchen storage differs")
    synthetic = spill(args.out / "spill-storage")
    for case, descriptor, storage in (("kitchen", spec, args.kitchen / "prepared"),
                                       ("spill", synthetic, args.out / "spill-storage")):
        path = args.out / f"{case}-v3.json"
        write_json(path, dict(descriptor, version=3, backend=BACKEND))
        validate_all(path, storage)
    write_json(args.out / "spill-v2.json", dict(synthetic, version=2, backend=streamed.v1.BACKEND))
    depths = np.array([1, 40, 16], dtype=np.float32)
    try:
        preview.check_depth_quantization(depths, depths > .01, xp=np)
    except ValueError as error:
        if "Legacy packed depth key exceeds" not in str(error):
            raise
    else:
        raise ValueError("Even-spill geometry did not cross the legacy depth limit")
    print(json.dumps({p.name: digest(p) for p in sorted(args.out.glob("*.json"))}, sort_keys=True))


if __name__ == "__main__":
    main()
