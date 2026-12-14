"""Guard one signed Flight process. Run from Phases/active with Python 3.13 -B.

First use --cpu to authenticate a build, inputs and sources without a Metal launch.
Replace --cpu by --preflight CPU_DIR/receipt.json --pin SHA256 --attest-m4 and
choose a fresh --out directory for each individually approved native process.

    python -B Native/Flight/guard.py --build BUILD_ROOT --binary-sha256 SHA256 \
        --cpu --synthetic PRIVATE/synthetic.bin --out NEW_CPU_DIR
    python -B Native/Flight/guard.py --build BUILD_ROOT --binary-sha256 SHA256 \
        --cpu --bench room 640 --out NEW_CPU_DIR

The second job accepts room or kitchen and 640 or 1280. Native output is
synthetic.bgra or frames/{stats.json,*.bgra}. The separate reference.py
--verify and --score checks take their input hashes from receipt.json.
PASS means signed execution plus envelope and output checks, never a quality verdict.
"""
import argparse
import json
import math
import os
from pathlib import Path
import platform
import resource
import subprocess
import sys
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
D = ROOT/"Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration"
sys.path.insert(0, str(D))
import phase140_gpu_lease as lease
import phase412_gpu_admission as guard
import run_phase181_matched_capacity as admission
from qualification_common import digest

LIMIT = 13 << 30
FIXTURE = "a37f4edeb950b43af8bf2136e7bca3e40322728c8266cdb6ec59c4b98e48cb65"
ANCHORS = {"room":[138,168], "kitchen":[90,49]}
BIN = "Splat Apple.app/Contents/MacOS/SplatApple"


def check(ok, text):
    if not ok:
        raise ValueError(text)


def verified_file(path):
    check(path.is_file() and path.resolve(strict=True) == path.absolute(), "Require regular canonical file: "+str(path))
    return digest(path)


def inventory(args):
    root = args.build.resolve(strict=True)
    exe = root/BIN
    app = root/"Splat Apple.app"
    check(sys.version_info[:2] == (3, 13) and platform.machine() == "arm64" and
          subprocess.check_output(["/usr/sbin/sysctl", "-n", "machdep.cpu.brand_string"], text=True,
                                  timeout=10).strip() == "Apple M4", "Not the reviewed M4 host")
    check(verified_file(exe) == args.binary_sha256, "Unreviewed executable")
    subprocess.run(["/usr/bin/codesign", "--verify", "--strict", "--deep", app], check=True, timeout=20)
    files = [BIN, "Splat Apple.app/Contents/Info.plist",
             *(f"Library/{scene}.{suffix}" for scene in ANCHORS for suffix in ("bin", "json"))]
    hashes = {name:verified_file(root/name) for name in files}
    check((root/"Checks/sha256.txt").read_text().splitlines() ==
          [hashes[name]+"  "+name for name in files[:2]+sorted(files[2:])], "Build checksums differ")
    if args.synthetic:
        check(verified_file(args.synthetic) == FIXTURE, "Wrong synthetic input")
        job = dict(mode="synthetic", input=FIXTURE, width=64, height=36)
    else:
        scene, width = args.bench
        check(scene in ANCHORS and width in ("640", "1280"), "Unsupported benchmark")
        job = dict(mode="bench", scene=scene, width=int(width), height=int(width)*9//16)
    paths = {Path(mod.__file__).resolve() for mod in tuple(sys.modules.values()) if getattr(mod, "__file__", None)}
    paths.update(HERE.glob("*.swift"))
    paths.update([HERE/"build.sh", HERE/"reference.py", HERE/"diagnose.py"])
    sources = {str(p.relative_to(ROOT)):verified_file(p) for p in sorted(paths)
               if p.is_relative_to(ROOT) and p.suffix in (".py", ".swift", ".sh")}
    check("mlx.core" not in sys.modules and "Native/Flight/guard.py" in sources, "Unexpected runtime")
    return dict(build=str(root), job=job, files=hashes, pins=verified_file(root/"Checks/Pins.swift"),
                sources=sources, python=sys.version, platform=platform.platform(), gpu_ceiling=15,
                minimum_free_pct=20, max_bytes=LIMIT, deadline_seconds=240)


def validate(stats, job, dest, pid):
    w, h = job["width"], job["height"]
    check(stats["device"] == "Apple M4" and stats["width"] == w and stats["height"] == h, "Wrong device or size")
    if job["mode"] == "synthetic":
        check(stats["visible"] == 6 and stats["attenuation"] == 1, "Synthetic projection")
        hashes = {dest.name:stats["sha256"]}
        directory = dest.parent
        rows = [stats]
    else:
        scene = job["scene"]
        anchors = ANCHORS[scene]
        check(stats["pid"] == pid and stats["scene"] == scene and stats["anchors"] == anchors
              and stats["warmups"] == len(stats["warmup_ms"]) == 12 and stats["frame_count"] == 180
              and 0 < stats["points"] <= 400000, "Wrong benchmark")
        keys = ("ms","visible","area","attenuation","allocated","rss")
        check(all(len(stats[key]) == 180 for key in keys), "Incomplete frame telemetry")
        rows = [{key:stats[key][i] for key in keys} for i in range(180)]
        times = stats["ms"]
        check(all(math.isfinite(t) and t > 0 for t in times+stats["warmup_ms"]), "Invalid duration")
        ordered = sorted(times)
        def quantile(q):
            index = q*(len(times)-1)
            i = int(index)
            return ordered[i]+(index-i)*(ordered[i+1]-ordered[i])
        for key, value in dict(median_ms=quantile(.5), p95_ms=quantile(.95), p99_ms=quantile(.99),
                               max_ms=max(times), fps=180000/sum(times)).items():
            check(math.isclose(value, stats[key], rel_tol=1e-9), "Bad "+key)
        hashes = stats["hashes"]
        motion = [f"motion-{i}.bgra" for i in range(0,180,45)]
        check(set(hashes) == set(motion+[f"{i}.bgra" for i in anchors]) and
              len({hashes[i] for i in motion}) == 4, "Capture list")
        directory = dest
        check({p.name for p in directory.iterdir()} == set(hashes) | {"stats.json"}, "Unexpected outputs")
    for row in rows:
        check(0 < row["visible"] <= stats.get("points",9) and 0 < row["area"] <= 48_000_000
              and 0 < row["attenuation"] <= 1 and 0 < row["allocated"] <= LIMIT and
              0 < row["rss"] <= LIMIT, "Resource or projection bound")
    for name, pin in hashes.items():
        path = directory/name
        check(verified_file(path) == pin and path.stat().st_size == w*h*4 and
              path.read_bytes()[3::4] == bytes([255])*(w*h), "Invalid capture "+name)
    return dict(hashes=hashes, peak_allocated=max(r["allocated"] for r in rows),
                peak_rss=max(r["rss"] for r in rows), max_area=max(r["area"] for r in rows))


def supervise(args, report, root):
    proof = report["inventory"]
    check(args.pin and args.attest_m4 and verified_file(args.preflight) == args.pin
          and json.loads(args.preflight.read_bytes()) == dict(status="PASS", cpu=True, inventory=proof),
          "Require reviewed CPU preflight")
    report.update(preflight=args.pin, lock_events=[], gpu_gate_attempts=[], executed=0)
    job = proof["job"]
    dest = root/("synthetic.bgra" if args.synthetic else "frames")
    argv = [str(Path(proof["build"])/BIN)]
    argv += ["--synthetic", str(args.synthetic.resolve())] if args.synthetic else ["--bench", *args.bench]
    argv.append(str(dest))
    log = root/"child.log"
    report["argv"] = argv
    with patch.object(admission, "CEILING", 15), lease.lease(report["lock_events"], check=guard.host_guard) as fd:
        gate = guard.admission(report, settle_seconds=4)
        report["gate"] = gate
        a, b = gate["confirmations"]
        admission.verify_interval([a,b])
        check(gate["ceiling"] == 15 and all(0 <= r["utilization_pct"] <= 15 for r in (a,b)), "GPU admission")
        env = dict(PATH="/usr/bin:/bin:/usr/sbin:/sbin", HOME=str(Path.home()),
                   SPLAT_LEASE_FD=str(fd), SPLAT_LEASE_PID=str(os.getpid()))
        try:
            with log.open("xb") as stream, subprocess.Popen(argv, pass_fds=(fd,), env=env, cwd=ROOT,
                                                           stdout=stream, stderr=subprocess.STDOUT) as child:
                report.update(pid=child.pid, executed=1, started=lease.utc_now())
                try:
                    child.wait(timeout=proof["deadline_seconds"])
                except BaseException:
                    child.kill()
                    child.wait()
                    raise
                finally:
                    report.update(exit_code=child.returncode, completed=lease.utc_now())
        finally:
            report["children_peak_rss"] = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
            report["after"] = guard.host_guard()
        check(child.returncode == 0 and 0 < report["children_peak_rss"] <= LIMIT, "Worker returned error or high RSS")
    check(report["lock_events"][-1]["event"] == "owner_closed", "Lease not closed")
    check(inventory(args) == proof, "Post-run provenance differs")
    stats_path = log if args.synthetic else dest/"stats.json"
    report.update(log_sha256=verified_file(log), stats_sha256=verified_file(stats_path))
    stats = json.loads(stats_path.read_bytes())
    report["outputs"] = validate(stats, job, dest, child.pid)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", type=Path, required=True)
    parser.add_argument("--binary-sha256", required=True)
    parser.add_argument("--out", type=Path, required=True)
    job = parser.add_mutually_exclusive_group(required=True)
    job.add_argument("--synthetic", type=Path)
    job.add_argument("--bench", nargs=2, metavar=("SCENE","WIDTH"))
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--cpu", action="store_true")
    mode.add_argument("--preflight", type=Path)
    parser.add_argument("--pin")
    parser.add_argument("--attest-m4", action="store_true")
    args = parser.parse_args()
    os.umask(0o077)
    args.out.mkdir(mode=0o700)
    root = args.out.resolve(strict=True)
    report = dict(status="FAIL", cpu=args.cpu)
    try:
        report["inventory"] = inventory(args)
        if args.cpu:
            check(not args.pin and not args.attest_m4, "No native flags during preflight")
        else:
            supervise(args, report, root)
        report["status"] = "PASS"
    except Exception as exc:
        report["error"] = str(exc)
        if not report.get("executed") and (isinstance(exc, lease.AdmissionBusy) or
                                           str(exc).startswith("GPU admission did not obtain")):
            report["status"] = "INCOMPLETE"
        raise
    finally:
        lease.atomic_json(root/"receipt.json", report)


if __name__ == "__main__":
    main()
