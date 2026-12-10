"""Build the private directional workflow wheel from the qualified GitHub tree."""
import argparse
import json
from pathlib import Path
from unittest.mock import patch

import build_phase352_corrected_wheel as archive
import build_phase359_workflow_wheel as earlier
from qualification_common import HERE, digest

DIST = earlier.DIST
VERSION = "0.5.0.dev371"
TAG = earlier.TAG
PACKAGE = DIST.replace("-", "_") + "-" + VERSION
REQUIREMENTS = earlier.REQUIREMENTS
FILES = (*earlier.FILES, "training/directional_identity.py", "training/deterministic_shape_directional.py",
         "training/directional_mean.py")
METADATA = earlier.METADATA.replace(earlier.VERSION, VERSION).replace(
    "authenticated SH0 packing, training, preview and PLY export",
    "authenticated SH0 packing, opt-in directional training, preview and PLY export")
PROFILE = HERE / "phase291_320/phase371_source_profile.json"


def profile():
    value = json.loads(PROFILE.read_bytes())
    if set(value["source_inventory"]) != set(FILES):
        raise ValueError("Unexpected directional package module inventory")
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
