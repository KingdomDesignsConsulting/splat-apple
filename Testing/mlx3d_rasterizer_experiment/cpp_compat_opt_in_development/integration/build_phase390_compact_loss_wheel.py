"""Build a private opt-in compact-loss wheel from the exact Phase 371 wheel."""

import argparse
import base64
import csv
from hashlib import sha256
from io import StringIO
import json
import os
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import build_phase371_directional_wheel as base
from qualification_common import HERE, ROOT, digest

DIST = base.DIST
VERSION = "0.5.0.dev390"
PACKAGE = DIST.replace("-", "_") + "-" + VERSION
TAG = base.TAG
REQUIREMENTS = base.REQUIREMENTS
METADATA = base.METADATA.replace(base.VERSION, VERSION).replace(
    "opt-in directional training, preview and PLY export",
    "opt-in directional training, preview and PLY export with a private compact-loss entry",
)
ENTRY = "mlx_gs.prepared_train_compact_loss"
BASE_SHA256 = "87676e20a3e3a7a0ba9c65c10df8178c30ed7395e3558d6612f0910b0f47d8fb"
BASE_WHEEL = (ROOT/"results/phase291-320/phase371-offline-directional-20261209-175029" /
              f"{base.PACKAGE}-{TAG}.whl")
ADDED = {
    "training/compact_loss_experimental.py": (
        HERE/"phase291_320/phase387_loss_candidate.py",
        "f5c14dbbb4441d61a94a45f299f93ecb476411643926444dd37fe60bd6af3531",
    ),
    "prepared_train_compact_loss.py": (
        HERE/"phase291_320/phase390_compact_loss_entry.py",
        "35d28cdde0b0fe79405c96edeec51f931be6acf6074ef606c4037e1af24973e3",
    ),
}
FILES = (*base.FILES, *ADDED)


def source_inventory():
    inventory = base.source_inventory()
    if set(inventory) != set(base.FILES) or inventory.keys() & ADDED.keys():
        raise ValueError("Phase 371 source inventory has changed")
    return {**inventory, **{name: expected for name, (_, expected) in ADDED.items()}}


def base_wheel_path(override=None):
    path = Path(override or os.environ.get("PHASE390_BASE_WHEEL", BASE_WHEEL)).resolve(strict=True)
    if path.name != BASE_WHEEL.name or digest(path) != BASE_SHA256:
        raise ValueError("Phase 371 base wheel differs")
    return path


def build(destination, base_wheel=None):
    expected = source_inventory()
    path = base_wheel_path(base_wheel)
    info = base.PACKAGE + ".dist-info/"
    with ZipFile(path) as archive:
        names = archive.namelist()
        allowed = {"mlx_gs/" + name for name in base.FILES} | {info + key for key in ("METADATA", "WHEEL", "RECORD")}
        if len(names) != len(allowed) or set(names) != allowed:
            raise ValueError("Phase 371 wheel member inventory differs")
        payload = {"mlx_gs/" + name: archive.read("mlx_gs/" + name) for name in base.FILES}
    for name, (source, _) in ADDED.items():
        payload["mlx_gs/" + name] = source.read_bytes()
    if any(sha256(payload["mlx_gs/" + name]).hexdigest() != expected[name] for name in expected):
        raise ValueError("Compact-loss wheel source bytes differ")

    info = PACKAGE + ".dist-info/"
    payload[info + "METADATA"] = METADATA.encode()
    payload[info + "WHEEL"] = f"Wheel-Version: 1.0\nRoot-Is-Purelib: true\nTag: {TAG}\n".encode()
    manifest = StringIO()
    record = csv.writer(manifest, lineterminator="\n")
    for name, data in payload.items():
        checksum = base64.urlsafe_b64encode(sha256(data).digest()).decode().rstrip("=")
        record.writerow((name, "sha256=" + checksum, len(data)))
    record.writerow((info + "RECORD", "", ""))
    payload[info + "RECORD"] = manifest.getvalue().encode()
    wheel = Path(destination)/f"{PACKAGE}-{TAG}.whl"
    with ZipFile(wheel, "x") as archive:
        for name, data in payload.items():
            archive.writestr(ZipInfo(name), data, compress_type=ZIP_DEFLATED)
    return wheel


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--wheel-dir", type=Path, required=True)
    cli.add_argument("--base-wheel", type=Path)
    args = cli.parse_args()
    args.wheel_dir.mkdir(parents=True, exist_ok=True)
    wheel = build(args.wheel_dir, args.base_wheel)
    print(json.dumps(dict(wheel=wheel.name, sha256=digest(wheel)), sort_keys=True))
