"""Phase 633. Reproduce signed package inventories for a matched comparison, CPU only."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
EXE = "Splat Apple.app/Contents/MacOS/SplatApple"
PINS = {
    "A": ("optin.py",
          "4f2a8b6a3b714490cb5fec37926cdba2fe731a4bbff34b14da7656680349b9b4",
          "43977f1fffa8917306e03210ad404825937e95ec3bb723145222998431f28740",
          "a80d644799753dc18785da044b196cdf93772d60cfb0528b6b661178e03b911b"),
    "B": ("clipped_only.py",
          "1be2a3e7a798ee22b9556e817da2d7e0e590d980372ebfa03ce54d7819b991cd",
          "9e517d839f27b57fff9b418bed8268700b7f8cf88aa04113a54eb37fe7e19bd8",
          "75f45a0f6c4ecf14cca1bf6d1ba0d69370a57d8990f0222c06515b515f82f22f")
}


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def check(value, message):
    if not value:
        raise ValueError(message)


def schedule():
    for hz in (0, 36, 72):
        for trial in ((1, 2) if hz else (1,)):
            for scene in ("room", "kitchen"):
                for arm in ("AB" if (scene == "room") == (trial == 1) else "BA"):
                    yield f"{scene}-{hz}-{trial}-{arm}", scene, hz, trial, arm


def main():
    parser = argparse.ArgumentParser()
    for name in ("rc2", "clipped", "installed", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    os.umask(0o077)
    args.out.mkdir(mode=0o700)
    out = args.out.resolve(strict=True)
    installed = args.installed.resolve(strict=True)
    package = {"A":args.rc2.resolve(strict=True), "B":args.clipped.resolve(strict=True)}
    check(installed != package["A"]/"Build", "Use installed RC2")
    common, identities, jobs = None, {}, []
    for key, scene, hz, trial, arm in schedule():
        wrapper, source, pin, binary = PINS[arm]
        script = HERE/wrapper
        home = package[arm]
        target = installed if arm == "A" else home/"Build"
        check(digest(script) == source and digest(home/"receipt.json") == pin and
              digest(target/EXE) == binary, "Signed package or wrapper changed")
        width = 1920 if hz else 1280
        mode = "pace" if hz else "bench"
        cmd = [sys.executable, "-IB", str(script), "guard", "--package", str(home),
               "--package-pin", pin, "--mode", mode, "--scene", scene, "--trial", str(trial),
               "--width", str(width)]
        if hz:
            cmd.extend(["--hz", str(hz)])
        if arm == "A":
            cmd.extend(["--installed", str(installed)])
        with (out/(key+".log")).open("xb") as log:
            subprocess.run(cmd+["--cpu", "--out", str(out/key)], stdout=log, stderr=log,
                           check=True, timeout=60)
        receipt = out/key/"receipt.json"
        record = json.loads(receipt.read_bytes())
        inv = record["inventory"]
        check(record == dict(cpu=True, status="PASS", inventory=inv), "Preflight failed")
        job = inv["job"]
        check((job["scene"],job["mode"],job["width"],job["trial"],job["points"],
               job.get("submit_hz",0),job.get("slots",job.get("frames"))) ==
              (scene,mode,width,trial,350000,hz,600 if hz else 180), "Wrong route")
        check((inv["gpu_ceiling"],inv["minimum_free_pct"],inv["max_bytes"],inv["deadline_seconds"])
              == (15,20,13*1024**3,240), "Resource limits changed")
        check(inv["files"][EXE] == binary and inv["package"] == pin and
              inv["build"] == str(target), "Package mismatch")
        identity = {k:v for k,v in inv.items() if k != "job"}
        check(identities.setdefault(arm,identity) == identity, "Cross-trial drift")
        library = {k:v for k,v in inv["files"].items() if k.startswith("Library/")}
        if common is None:
            common = library
        check(len(common) == 4 and library == common, "Unmatched assets")
        jobs.append(dict(key=key, guard=cmd, receipt=digest(receipt)))
    with (out/"manifest.json").open("x") as f:
        json.dump(dict(status="PASS", source=digest(Path(__file__)), jobs=jobs,
                       library=common, minimum_yield_seconds=5), f, indent=2, sort_keys=True)
    print(out, digest(out/"manifest.json"))


if __name__ == "__main__":
    main()
