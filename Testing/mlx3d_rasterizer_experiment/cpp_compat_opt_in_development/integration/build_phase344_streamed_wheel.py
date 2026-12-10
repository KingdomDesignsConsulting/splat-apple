"""Build the distinct opt-in v2 workflow wheel from its frozen Git-object profile."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from unittest.mock import patch

import run_phase229_training_install as packer
import build_phase339_prepared_wheel as prior
from qualification_common import HERE, ROOT, digest

DIST = prior.DIST
VERSION = "0.2.0.dev344"
PACKAGE = DIST.replace("-", "_") + "-" + VERSION
REQUIREMENTS = prior.REQUIREMENTS
FILES = (*prior.FILES, "prepared_train_streamed.py", "training/bounded_tiles_keyfix.py")
METADATA = prior.METADATA.replace(prior.VERSION, VERSION).replace("prepared SH0 training and preview",
                                                               "prepared and streamed SH0 training and versioned preview")
PROFILE = HERE/"phase291_320/phase344_source_profile.json"


def profile():
    data = json.loads(PROFILE.read_bytes())
    if set(data["source_inventory"]) != set(FILES):
        raise ValueError("Frozen workflow module list differs")
    return data


def frozen_blob(name):
    spec = profile()
    for commit in (spec["github_commit"], spec["source_commit"]):
        command = ["git", "-C", str(ROOT)]
        tree = subprocess.run([*command, "rev-parse", "--verify", commit+"^{tree}"],
                              capture_output=True, text=True)
        if tree.returncode:
            continue
        if tree.stdout.strip() != spec["source_tree"]:
            raise ValueError("Qualified Git tree differs")
        return subprocess.check_output([*command,"cat-file","blob",f"{commit}:{name}"])
    raise ValueError("Qualified GitHub tree unavailable in this clone")


def source_inventory():
    return profile()["source_inventory"]


def build(destination):
    inventory = source_inventory()
    with TemporaryDirectory(prefix="splat344-source-") as temp:
        snapshot = Path(temp)
        for name, expected in inventory.items():
            blob = frozen_blob("mlx_gs/" + name)
            if sha256(blob).hexdigest() != expected:
                raise ValueError("Frozen source hash differs: " + name)
            path = snapshot/"mlx_gs"/name
            path.parent.mkdir(parents=True,exist_ok=True)
            path.write_bytes(blob)
        with patch.multiple(packer,ROOT=snapshot,FILES=FILES,PACKAGE=PACKAGE,METADATA=METADATA):
            return packer.build(destination)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--wheel-dir",type=Path,required=True)
    args=cli.parse_args()
    args.wheel_dir.mkdir(exist_ok=True,parents=True)
    wheel=build(args.wheel_dir)
    print(json.dumps(dict(wheel=wheel.name,sha256=digest(wheel)),sort_keys=True))
