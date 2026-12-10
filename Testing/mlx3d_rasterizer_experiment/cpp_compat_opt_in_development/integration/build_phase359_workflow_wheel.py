"""Build a private consolidated workflow wheel from the exact selected Git tree."""
import argparse
import json
from pathlib import Path
from unittest.mock import patch

import build_phase352_corrected_wheel as archive
from qualification_common import HERE, digest

DIST = archive.DIST
VERSION = "0.4.0.dev359"
TAG = archive.TAG
PACKAGE = DIST.replace("-", "_") + "-" + VERSION
REQUIREMENTS = archive.REQUIREMENTS
FILES = (*archive.FILES, "pack_prepared_streamed.py", "export_checkpoint_ply.py")
METADATA = archive.METADATA.replace(archive.VERSION, VERSION).replace(
    "prepared and streamed SH0 training and backend-bound corrected training and preview",
    "authenticated SH0 packing, training, preview and PLY export")
PROFILE = HERE / "phase291_320/phase359_source_profile.json"


def profile():
    value = json.loads(PROFILE.read_bytes())
    if set(value["source_inventory"]) != set(FILES):
        raise ValueError("Unexpected consolidated module inventory")
    return value


def source_inventory():
    return profile()["source_inventory"]


def frozen_blob(name):
    with patch.multiple(archive, PROFILE=PROFILE, FILES=FILES):
        return archive.frozen_blob(name)


def build(destination):
    with patch.multiple(archive, PROFILE=PROFILE, FILES=FILES, VERSION=VERSION, PACKAGE=PACKAGE, METADATA=METADATA):
        return archive.build(destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wheel-dir", type=Path, required=True)
    args = parser.parse_args()
    args.wheel_dir.mkdir(parents=True, exist_ok=True)
    wheel = build(args.wheel_dir)
    print(json.dumps(dict(wheel=wheel.name, sha256=digest(wheel)), sort_keys=True))
