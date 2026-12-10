"""Recover the archived Phase 339 wheel from immutable GitHub tree objects, offline."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import build_phase339_prepared_wheel as archive

GITHUB_SOURCE = "824a5ff6a78f9e91cf4309e40814986e8990ea77"
SOURCE_TREE = "fc96f93c35eaa46cf90c8ffc5b9dbf6f6f15f832"
WHEEL = "3933d3de7284be9b17c25fd1c1186b82ee5ab3e13872d2821f0f4531ebfab88e"


def recover(repo, destination):
    command = ["git", "--no-replace-objects", "-C", str(repo)]
    tree = subprocess.check_output([*command, "rev-parse", "--verify", GITHUB_SOURCE + "^{tree}"], text=True).strip()
    if tree != SOURCE_TREE:
        raise ValueError("Published archive source tree differs")
    destination.mkdir(parents=True, exist_ok=False)
    with patch.dict(os.environ, {"GIT_NO_REPLACE_OBJECTS": "1"}), patch.multiple(archive, ROOT=repo, SOURCE_COMMIT=tree):
        wheel = archive.build(destination)
    actual = sha256(wheel.read_bytes()).hexdigest()
    if actual != WHEEL:
        raise ValueError("Recovered wheel differs from qualified artifact")
    return dict(github_commit=GITHUB_SOURCE, tree=tree, filename=wheel.name, sha256=actual)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--wheel-dir", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(recover(args.repo.resolve(strict=True), args.wheel_dir.resolve()), sort_keys=True))
