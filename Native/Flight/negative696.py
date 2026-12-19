"""Relocate the installed RC5 package and exercise Living Room input refusals on disposable copies."""
import argparse
from hashlib import file_digest
import json
import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory


PIN = "8d750f701cf5ea79eaf2dd380c11cd7f15e0cf5035c6236e87e88cea54ef6ef0"
APP = "Splat Apple.app"
BIN = APP + "/Contents/MacOS/SplatApple"
EXPECTED = ["room 350000 255", "kitchen 350000 255", "living-room 147442 248", "PASS verify"]


def check(value, reason):
    if not value:
        raise ValueError(reason)


def digest(path):
    check(path.is_file() and not path.is_symlink(), "Expected regular file")
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def manifest(root):
    check(root.is_dir() and not root.is_symlink(), "Package root")
    result = {}
    for path in root.rglob("*"):
        check(not path.is_symlink() and (path.is_file() or path.is_dir()), "Unexpected entry")
        if path.is_file() and path.name != ".DS_Store":
            result[str(path.relative_to(root))] = digest(path)
    return result


def invoke(root):
    return subprocess.run([str(root / BIN), "--verify"], cwd=root, text=True,
                          capture_output=True, timeout=50, env={"PATH": "/usr/bin:/bin:/usr/sbin:/sbin",
                                                                "HOME": str(Path.home()), "LC_ALL": "C"})


def copy(original, pending):
    pending.mkdir()
    for name in (APP, "Library"):
        shutil.copytree(original / name, pending / name)


def mutate(root, case):
    library = root / "Library"
    binary = library / "living-room.bin"
    poses = library / "living-room.json"
    detached = root / "Detached"
    if case == "missing-bin":
        binary.unlink()
    elif case == "missing-cameras":
        poses.unlink()
    elif case == "zero-length-bin":
        binary.write_bytes(b"")
    elif case == "trailing-byte":
        with binary.open("ab") as stream:
            stream.write(b"\0")
    elif case == "wrong-scene-bin":
        shutil.copyfile(library / "kitchen.bin", binary)
    elif case == "wrong-scene-cameras":
        shutil.copyfile(library / "room.json", poses)
    elif case == "corrupt-bin":
        with binary.open("r+b") as stream:
            stream.seek(128)
            byte = stream.read(1)
            stream.seek(128)
            stream.write(bytes([byte[0] ^ 1]))
    elif case == "symlink-bin":
        binary.rename(detached)
        binary.symlink_to("../Detached")
    elif case == "symlink-library":
        library.rename(detached)
        library.symlink_to("Detached", target_is_directory=True)
    elif case == "malformed-camera-json":
        poses.write_text("{invalid", encoding="utf-8")
    else:
        raise ValueError("Unknown case")


CASES = ("missing-bin", "missing-cameras", "zero-length-bin", "trailing-byte", "wrong-scene-bin",
         "wrong-scene-cameras", "corrupt-bin", "symlink-bin", "symlink-library", "malformed-camera-json")


def main(args):
    os.umask(0o077)
    check(digest(args.install) == PIN, "Exact installation receipt")
    expected = json.loads(args.install.read_bytes())["manifest"]
    original = args.build.resolve(strict=True)
    check(manifest(original) == expected, "Installed baseline changed")
    args.out.mkdir(mode=0o700)
    failures = {}
    with TemporaryDirectory(dir=args.out) as location:
        root = Path(location)
        control = root / "Control"
        copy(original, control)
        signed = subprocess.run(["/usr/bin/codesign", "--verify", "--strict", "--deep", control / APP],
                                capture_output=True, timeout=20)
        check(signed.returncode == 0, "Control signature")
        good = invoke(control)
        check(good.returncode == 0 and good.stdout.strip().splitlines() == EXPECTED, "Control entry")
        for case in CASES:
            path = root / case
            copy(original, path)
            mutate(path, case)
            result = invoke(path)
            check(result.returncode == 1 and "PASS verify" not in result.stdout, "Accepted invalid input " + case)
            failures[case] = dict(exit_code=result.returncode, refusal=True)
            shutil.rmtree(path)
    check(manifest(original) == expected, "Installed baseline changed after tests")
    output = args.out / "report.json"
    with output.open("x") as stream:
        json.dump(dict(status="PASS", phase=696, source=digest(Path(__file__)), installed_receipt=PIN,
                       control="signed relocated three-scene --verify", negatives=failures,
                       gpu=False, installed_writes=0), stream, sort_keys=True, indent=2)
        stream.write("\n")
    print(digest(output))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("install", "build", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    main(parser.parse_args())
