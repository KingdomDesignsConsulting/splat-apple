"""Build the source-qualified macOS 26 arm64 corrected SH0 workflow archive."""
import argparse
import base64
import csv
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
import subprocess
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import build_phase344_streamed_wheel as prior
from qualification_common import HERE, ROOT

DIST = prior.DIST
VERSION = "0.3.0.dev352"
TAG = "py3-none-macosx_26_0_arm64"
PACKAGE = DIST.replace("-", "_") + "-" + VERSION
REQUIREMENTS = prior.REQUIREMENTS
FILES = (*prior.FILES, "training/deterministic_shape_keyfix.py", "training/keyfix_identity.py")
METADATA = prior.METADATA.replace(prior.VERSION, VERSION).replace("versioned preview","backend-bound corrected training and preview")
PROFILE = HERE/"phase291_320/phase352_source_profile.json"


def profile():
    value=json.loads(PROFILE.read_bytes())
    if set(value["source_inventory"]) != set(FILES):
        raise ValueError("Expected 25 frozen package modules")
    return value


def source_inventory():
    return profile()["source_inventory"]


def frozen_source(spec):
    command=["git","--no-replace-objects","-C",str(ROOT)]
    for commit in (spec["github_commit"],spec["source_commit"]):
        tree=subprocess.run([*command,"rev-parse","--verify",commit+"^{tree}"],capture_output=True,text=True)
        if tree.returncode:
            continue
        if tree.stdout.strip()!=spec["source_tree"]:
            raise ValueError("Frozen source tree changed")
        return command,commit
    raise ValueError("Frozen GitHub tree unavailable")


def frozen_blob(name):
    command, commit = frozen_source(profile())
    return subprocess.check_output([*command, "cat-file", "blob", commit + ":" + name])


def build(destination):
    spec=profile()
    command,commit=frozen_source(spec)
    files={}
    for name in FILES:
        key="mlx_gs/"+name
        data=subprocess.check_output([*command,"cat-file","blob",commit+":"+key])
        if sha256(data).hexdigest()!=spec["source_inventory"][name]:
            raise ValueError("Module differs: "+name)
        files[key]=data
    info=PACKAGE+".dist-info/"
    files[info+"METADATA"]=METADATA.encode()
    files[info+"WHEEL"]=f"Wheel-Version: 1.0\nRoot-Is-Purelib: true\nTag: {TAG}\n".encode()
    manifest=StringIO()
    record=csv.writer(manifest,lineterminator="\n")
    for name,data in files.items():
        checksum=base64.urlsafe_b64encode(sha256(data).digest()).decode().rstrip("=")
        record.writerow((name,"sha256="+checksum,len(data)))
    record.writerow((info+"RECORD","",""))
    files[info+"RECORD"]=manifest.getvalue().encode()
    wheel=destination/f"{PACKAGE}-{TAG}.whl"
    with ZipFile(wheel,"x") as archive:
        for name,data in files.items():
            archive.writestr(ZipInfo(name),data,compress_type=ZIP_DEFLATED)
    return wheel


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--wheel-dir",type=Path,required=True)
    args=p.parse_args()
    args.wheel_dir.mkdir(exist_ok=True,parents=True)
    path=build(args.wheel_dir)
    print(path.name,sha256(path.read_bytes()).hexdigest())
