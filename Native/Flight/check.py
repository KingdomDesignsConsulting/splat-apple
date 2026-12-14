"""Freeze the reviewed library or exercise a signed local Flight app without starting Metal."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import plistlib
import shutil
import subprocess
from tempfile import TemporaryDirectory

APP = Path("Splat Apple.app")
EXE = APP / "Contents/MacOS/SplatApple"
PLIST = APP / "Contents/Info.plist"
MEMBERS = (EXE, PLIST, APP / "Contents/_CodeSignature/CodeResources")
NEGATIVES = ("missing", "corrupt", "trailing", "symlink", "swapped", "invalid-pose")


def check(ok, label):
    if not ok:
        raise ValueError(label)


def digest(path):
    check(path.is_file() and not path.is_symlink(), "Expected regular file " + path.name)
    return sha256(path.read_bytes()).hexdigest()


def verified(report, pin):
    check(digest(report) == pin, "Unreviewed report")
    summary = json.loads(report.read_bytes())
    rows = summary["scenes"]
    check(summary["status"] == "PASS" and sorted(row["scene"] for row in rows) == ["kitchen", "room"],
          "Both training scenes required")
    hashes = {}
    for row in rows:
        scene = row["scene"]
        check(row["raw_reads"] == row["dev_reads"] == row["final_reads"] == 0 and
              row["train_targets"] == 255 and 0 < row["rows"] <= 400000, "Training scope or population")
        for suffix, key in ((".bin", "binary"), (".json", "cameras")):
            name = scene + suffix
            path = report.parent / name
            check(digest(path) == row[key], "Candidate identity changed")
            if suffix == ".bin":
                check(path.stat().st_size == 64 * row["rows"], "Unexpected point data length")
            else:
                cameras = json.loads(path.read_bytes())
                check(len(cameras["poses"]) == 255 and all(len(p) == 16 for p in cameras["poses"]), "Camera data")
            hashes[name] = row[key]
    return hashes


def pin_source(hashes):
    rows = [f'    "{name}": "{hashes[name]}",' for name in sorted(hashes)]
    return ("let pins: [String: String] = [\n" + "\n".join(rows) + "\n]\n").encode()


def invoke(directory, *argv, expected=0):
    result = subprocess.run([str(v) for v in argv], cwd=directory, capture_output=True,
                            timeout=60, text=True, env={"PATH": "/usr/bin:/bin:/usr/sbin:/sbin",
                                                        "HOME": str(Path.home()), "LC_ALL": "C"})
    check(result.returncode == expected, f"{argv[-1]} exited {result.returncode}, expected {expected}: {result.stderr[:300]}")
    return dict(code=result.returncode, stdout=result.stdout.strip(), stderr=result.stderr.strip())


def inventory(build, hashes):
    library = build / "Library"
    app = build / APP
    check(not library.is_symlink() and not app.is_symlink() and
          {p.name for p in library.iterdir()} == set(hashes), "Unexpected library inventory")
    check(not any(p.is_symlink() for p in app.rglob("*")) and
          {p.relative_to(build) for p in app.rglob("*") if p.is_file()} == set(MEMBERS), "Unexpected signed payload")
    check(all(digest(library / name) == pin for name, pin in hashes.items()), "Packaged library differs")
    info = plistlib.loads((build / PLIST).read_bytes())
    check(info["CFBundleIdentifier"] == "com.kingdomdesignsconsulting.splatapple.flight" and
          info["CFBundleExecutable"] == EXE.name and info["LSMinimumSystemVersion"] == "14.0", "Wrong bundle")
    signature = invoke(build, "/usr/bin/codesign", "--verify", "--strict", "--deep", str(app))
    check(invoke(build, "/usr/bin/lipo", "-archs", EXE)["stdout"] == "arm64", "Expected arm64")
    dependencies = invoke(build, "/usr/bin/otool", "-L", EXE)["stdout"].splitlines()[1:]
    check(dependencies and all(line.strip().startswith(("/System/Library/", "/usr/lib/")) for line in dependencies),
          "Non-system app dependency")
    return dict(version=info["CFBundleShortVersionString"], build=info["CFBundleVersion"],
                bundle={str(name): digest(build / name) for name in MEMBERS}, signature=signature,
                dependencies=dependencies, library=hashes)


def mutate(library, case):
    room, kitchen = library / "room.bin", library / "kitchen.bin"
    if case == "missing":
        room.rename(library.parent / "omitted")
    elif case == "corrupt":
        with kitchen.open("r+b") as file:
            file.seek(128)
            old = file.read(1)
            file.seek(128)
            file.write(bytes([old[0] ^ 1]))
    elif case == "trailing":
        with room.open("ab") as file:
            file.write(b"\x00")
    elif case == "symlink":
        kitchen.rename(library.parent / "detached")
        kitchen.symlink_to("../detached")
    elif case == "swapped":
        for suffix in (".bin", ".json"):
            one, two = library / ("room" + suffix), library / ("kitchen" + suffix)
            spare = library.parent / "exchange"
            one.rename(spare)
            two.rename(one)
            spare.rename(two)
    elif case == "invalid-pose":
        camera = library / "kitchen.json"
        spec = json.loads(camera.read_bytes())
        spec["poses"][0][12] = -1
        camera.write_text(json.dumps(spec, separators=(",", ":")))
    else:
        raise AssertionError(case)


def clean(build, commands):
    results = {}
    for option, expected in commands.items():
        result = invoke(build, EXE, option)
        check(result["stdout"].splitlines()[-1:] == [expected], "Missing clean validation marker")
        results[option] = result
    return results


def exercise(args, hashes):
    build = args.build.resolve(strict=True)
    commands = {"--verify": "PASS verify"}
    if not args.benchmark_only:
        commands["--navigation-test"] = "PASS navigation"
    before = inventory(build, hashes)
    initial = clean(build, commands)
    rejected = {}
    for case in NEGATIVES:
        with TemporaryDirectory(prefix="flight check ") as tmp:
            scratch = Path(tmp)
            shutil.copytree(build / APP, scratch / APP)
            shutil.copytree(build / "Library", scratch / "Library")
            check(inventory(scratch, hashes) == before, "Copy differs before mutation")
            mutate(scratch / "Library", case)
            rejected[case] = invoke(scratch, EXE, "--verify", expected=1)
            check("PASS" not in rejected[case]["stdout"] and "Splat Apple:" in rejected[case]["stderr"], "Failure emitted success")
    recovery = clean(build, commands)
    check(before == inventory(build, hashes) and recovery == initial, "Original app or output changed")
    return dict(status="PASS", navigation=not args.benchmark_only, report_sha256=args.report_sha256,
                script=digest(Path(__file__)), inventory=before, before=initial, rejections=rejected,
                after=recovery, rejection_scope="Invalid library bytes must fail the pinned app")


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--report", type=Path, required=True)
    cli.add_argument("--report-sha256", required=True)
    option = cli.add_mutually_exclusive_group(required=True)
    option.add_argument("--pins-out", type=Path)
    option.add_argument("--build", type=Path)
    cli.add_argument("--out", type=Path)
    cli.add_argument("--benchmark-only", action="store_true")
    args = cli.parse_args()
    os.umask(0o077)
    hashes = verified(args.report, args.report_sha256)
    if args.pins_out:
        check(not args.benchmark_only and args.out is None, "Pin generation only")
        with args.pins_out.open("xb") as stream:
            stream.write(pin_source(hashes))
        print(digest(args.pins_out))
        return
    check(args.out is not None and not args.out.resolve().is_relative_to(args.build.resolve()),
          "Use fresh evidence outside the build")
    with args.out.open("x") as stream:
        try:
            result = exercise(args, hashes)
        except Exception as error:
            json.dump(dict(status="FAIL", detail=str(error)), stream)
            raise
        json.dump(result, stream, sort_keys=True, indent=2)
    print(digest(args.out))


if __name__ == "__main__":
    main()
