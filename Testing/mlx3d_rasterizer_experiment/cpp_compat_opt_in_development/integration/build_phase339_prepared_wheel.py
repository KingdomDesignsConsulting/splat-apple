"""Build the private, source-pinned Phase 339 prepared-workflow wheel."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from unittest.mock import patch

from qualification_common import ROOT, digest
import run_phase229_training_install as packer
from run_phase259_practical_install import FILES as PRACTICAL_FILES

SOURCE_COMMIT = "52150b00a95b42dd8e9ed7c20f2b98ed445a911f"
DIST = "splat-apple-prepared-workflow"
VERSION = "0.1.0.dev339"
PACKAGE = DIST.replace("-", "_") + "-" + VERSION
FILES = (*PRACTICAL_FILES, "prepared_train.py", "preview_checkpoint.py", "training/deterministic_shape.py")
SOURCE_MANIFEST_SHA = "ef74ff5b33610026380f74847313181870858c858c8ef4f4929816c5a9934b25"
REQUIREMENTS = ("mlx==0.32.4", "mlx-metal==0.32.4", "numpy==2.4.2", "pillow==13.0.0")
METADATA = (
    f"Metadata-Version: 2.1\nName: {DIST}\nVersion: {VERSION}\n"
    "Summary: Private Apple Silicon prepared SH0 training and preview experiment\n"
    "Requires-Python: >=3.13,<3.14\n" + "".join(f"Requires-Dist: {r}\n" for r in REQUIREMENTS)
)


def frozen_blob(name):
    return subprocess.check_output(["git", "-C", str(ROOT), "cat-file", "blob", f"{SOURCE_COMMIT}:{name}"])


def source_inventory():
    inventory = {name: hashlib.sha256(frozen_blob("mlx_gs/" + name)).hexdigest() for name in FILES}
    canonical = json.dumps(inventory, sort_keys=True, separators=(",", ":")).encode()
    if hashlib.sha256(canonical).hexdigest() != SOURCE_MANIFEST_SHA:
        raise ValueError("Prepared-workflow wheel source differs from the qualified source inventory")
    return inventory


def build(destination):
    expected = source_inventory()
    with TemporaryDirectory(prefix="splat-wheel-source-") as folder:
        snapshot = Path(folder)
        for name, sha in expected.items():
            path = snapshot / "mlx_gs" / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(frozen_blob("mlx_gs/" + name))
            if digest(path) != sha:
                raise ValueError("Frozen source digest mismatch")
        with patch.multiple(packer, ROOT=snapshot, FILES=FILES, PACKAGE=PACKAGE, METADATA=METADATA):
            return packer.build(destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wheel-dir", required=True, type=Path)
    args = parser.parse_args()
    args.wheel_dir.mkdir(parents=True, exist_ok=True)
    wheel = build(args.wheel_dir)
    print(json.dumps({"wheel": wheel.name, "sha256": digest(wheel)}, sort_keys=True))
