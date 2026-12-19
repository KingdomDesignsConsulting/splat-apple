"""Independently verify installed private build inventories and signatures."""
import argparse
from hashlib import file_digest, sha256
import json
import os
from pathlib import Path
import subprocess


PINS = {
    "phase648-baselines.ptKZOt/baseline.json": "68d317b65a6e2321d14ad0f5b88533df64876d9025ccf31cd2a50794484d8c53",
    "phase651-install-prep.GzVfvF/installed.json": "518d947dcda3ea443e190f32b5a8cf4d7be51bf6491ae6e134f0944703d8cd4c",
    "phase656-release-prep.VSZjHB/installed.json": "2ddcac86c4f7683f76c7abd7bba8490576d47b91a94025095ef40aeb3f2db9b8",
    "phase666-release-prep.02fghI/installed.json": "8d750f701cf5ea79eaf2dd380c11cd7f15e0cf5035c6236e87e88cea54ef6ef0",
}


def check(value, reason):
    if not value:
        raise ValueError(reason)


def digest(path):
    check(path.is_file() and not path.is_symlink(), "Expected regular file")
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def inventory(root):
    check(root.is_dir() and not root.is_symlink(), "Build root")
    files = {}
    for path in sorted(root.rglob("*")):
        check(not path.is_symlink() and (path.is_file() or path.is_dir()), "Invalid filesystem entry")
        if path.is_file() and path.name != ".DS_Store":
            files[str(path.relative_to(root))] = digest(path)
    return files


def main(args):
    os.umask(0o077)
    original = {}
    for name, pin in PINS.items():
        path = args.results / name
        check(digest(path) == pin, "Immutable installation manifest")
        receipt = json.loads(path.read_bytes())
        check(receipt["status"] == "PASS", "Installation receipt")
        if "versions" in receipt:
            original.update(receipt["versions"])
        else:
            version = receipt["build"] if "build" in receipt else receipt["name"]
            check(version not in original, "Duplicate version")
            original[version] = receipt["manifest"]
    check(len(original) == 8, "Eight versions expected")
    verified = {}
    for name, expected in sorted(original.items()):
        app = args.build / name
        actual = inventory(app)
        check(actual == expected, "Changed historical build " + name)
        signature = subprocess.run(["/usr/bin/codesign", "--verify", "--strict", "--deep", app / "Splat Apple.app"],
                                   capture_output=True, text=True, timeout=30)
        check(signature.returncode == 0, "Signature failed " + name)
        verified[name] = dict(files=len(actual), signature="PASS", manifest_sha256=sha256(
            json.dumps(actual, sort_keys=True, separators=(",", ":")).encode()).hexdigest())
    args.out.mkdir(mode=0o700)
    output = args.out / "report.json"
    with output.open("x") as stream:
        json.dump(dict(status="PASS", phase=695, source=digest(Path(__file__)), pinned_manifests=PINS,
                       versions=verified, total_files=sum(row["files"] for row in verified.values()), gpu=False,
                       build_writes=0), stream, sort_keys=True, indent=2)
        stream.write("\n")
    print(digest(output))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("results", "build", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    main(parser.parse_args())
