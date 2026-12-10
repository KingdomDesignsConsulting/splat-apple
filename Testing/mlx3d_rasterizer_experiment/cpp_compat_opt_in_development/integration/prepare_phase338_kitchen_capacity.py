"""Prepare one higher-resolution Kitchen fixture from the frozen training cohort only."""

import argparse
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import sys

import numpy as np
from PIL import Image

from phase295_prepare_sh0 import raster_intrinsics
from qualification_common import HERE, ROOT, digest, write_report
from run_phase297_replay import check
import run_phase336_prepared_training as parent


WIDTH, HEIGHT = 336, 252
TRAIN_COUNT = 255
SOURCE_IMAGE_LIMIT = 32 * 2**20
PHASE336_RECEIPT_SHA = "3cfb7394d3906b1dca53e8bab69acb919c92281cdea48ef1af75fd00d21bb127"
PINS = {
    "run_phase336_prepared_training.py": "4b0848197de2c255d7d17071fc694e976f57b73bacd1153acf9d5de90fa7a477",
    "phase295_prepare_sh0.py": "26a05dec1f60363fe6720b7a1ef06eee52d500a73eab2f633590b3296ea29889",
    "phase291_320/phase336_prepared_fixture_readback.json":
        "cbbb35d2573bf0e4a38a8d1962f5d098b9f4fdb01c2126e4a492c0d0d97e9213",
}


def prepare(out):
    sys.path.insert(0, str(ROOT))
    from mlx_gs import prepared_train, preview_checkpoint
    from mlx_gs.training.practical_checkpoint import FIELDS

    check(all(digest(HERE / name) == expected for name, expected in PINS.items()),
          "Pinned Phase 336 preparation source differs")
    check(not os.path.lexists(out) and out.parent.is_dir(), "Expected a new output under an existing directory")
    check(os.environ["KITCHEN_PHASE336_PREPARED_SHA256"] == PHASE336_RECEIPT_SHA,
          "Expected the physical Phase 336 fixture receipt")
    old_descriptor, old_bundle, old_receipt = parent.prepared()
    old, arrays = prepared_train.load_prepared(old_descriptor, old_receipt["descriptor_sha256"], old_bundle)
    train, sampler, original_init, lineage = parent.origin()
    check(old["size"] == [256, 192] and old["sampler_order"] == sampler and
          [r["role"] for r in train] == ["train"] * TRAIN_COUNT, "Parent scope or sampler differs")
    copied = (*FIELDS, "W2C")
    with np.load(original_init, allow_pickle=False) as init:
        for key in copied:
            expected = init[key][:TRAIN_COUNT] if key == "W2C" else init[key]
            check(np.array_equal(arrays[key], expected), f"Phase 336 initial {key} differs from Phase 331")
    check(len(arrays["means"]) == 4096, "Expected the original 4,096-point initialization")

    image_root = Path(os.environ["KITCHEN_PHASE329_TRAIN_IMAGES"]).resolve(strict=True)
    map_path = image_root.parent / "receipt.json"
    check(image_root.name == "train_images" and digest(map_path) == lineage["map_receipt_sha256"],
          "Expected the Phase 329 train-only image stage")
    receipt = json.loads(map_path.read_text())
    names = [r["name"] for r in train]
    check(receipt["heldout_image_reads"] == 0 and len(names) == len(set(names)) == TRAIN_COUNT and
          receipt["registered_names"] == names and {p.name for p in image_root.iterdir()} == set(names) and
          {r["name"]: r["sha256"] for r in receipt["training_views"]} == {r["name"]: r["sha256"] for r in train},
          "Source images differ from the fixed training-only inventory")

    scale = np.array([WIDTH / old["size"][0], HEIGHT / old["size"][1]] * 2)
    half_pixel = np.array([0., 0., .5, .5])
    intrinsics = np.array([raster_intrinsics(r["intrinsics"], r["image_size"], (WIDTH, HEIGHT)) for r in train])
    old_intrinsics = np.array([raster_intrinsics(r["intrinsics"], r["image_size"], old["size"]) for r in train])
    check(np.array_equal(old_intrinsics, arrays["intrinsics"]) and
          np.allclose(intrinsics, (old_intrinsics + half_pixel) * scale - half_pixel, rtol=0, atol=1e-12) and
          scale[0] == scale[1] == 1.3125, "Resized intrinsics changed ROI or pixel-center convention")

    targets = np.empty((TRAIN_COUNT, HEIGHT, WIDTH, 3), dtype=np.uint8)
    for index, row in enumerate(train):
        content = preview_checkpoint.read_verified(image_root / row["name"], row["sha256"], SOURCE_IMAGE_LIMIT)
        with Image.open(BytesIO(content)) as image:
            check(list(image.size) == row["image_size"], "Source training image dimensions differ")
            targets[index] = np.asarray(image.convert("RGB").resize((WIDTH, HEIGHT), Image.Resampling.LANCZOS))

    out.mkdir()
    bundle = out / "prepared.npz"
    with bundle.open("xb") as stream:
        np.savez(stream, **{key: arrays[key] for key in copied}, intrinsics=intrinsics, targets=targets)
    spec = dict(old, size=[WIDTH, HEIGHT], prepared_sha256=digest(bundle))
    descriptor = out / "descriptor.json"
    with descriptor.open("xb") as stream:
        stream.write(parent.exact_json(spec))
    descriptor_sha = digest(descriptor)
    verified, decoded = prepared_train.load_prepared(descriptor, descriptor_sha, bundle)
    check(verified == spec and np.array_equal(decoded["intrinsics"], intrinsics) and
          np.array_equal(decoded["targets"], targets) and all(np.array_equal(decoded[k], arrays[k]) for k in copied),
          "Production CPU validation or serialized prepared payload differs")
    result = dict(
        phase=338, status="PASS", size=[WIDTH, HEIGHT], parent_size=old["size"], seed=old["seed"], **lineage,
        parent_fixture_receipt_sha256=PHASE336_RECEIPT_SHA, parent_prepared_sha256=old["prepared_sha256"],
        descriptor_sha256=descriptor_sha, prepared_sha256=spec["prepared_sha256"], prepared_bytes=bundle.stat().st_size,
        target_bytes=targets.nbytes, train_reads=TRAIN_COUNT, dev_reads=0, final_reads=0,
        initial_population=len(arrays["means"]), pixel_ratio=WIDTH*HEIGHT/(old["size"][0]*old["size"][1]),
        w2c_sha256=sha256(arrays["W2C"].tobytes()).hexdigest(), intrinsics_sha256=sha256(intrinsics.tobytes()).hexdigest(),
        targets_sha256=sha256(targets.tobytes()).hexdigest(),
        sampler_order_sha256=sha256(parent.exact_json(sampler)).hexdigest(),
    )
    path = out / "receipt.json"
    write_report(path, result)
    print(json.dumps(dict(fixture_receipt_sha256=digest(path), **result), sort_keys=True))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", required=True, type=Path)
    prepare(cli.parse_args().out)
