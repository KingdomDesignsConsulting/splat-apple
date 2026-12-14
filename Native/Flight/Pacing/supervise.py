"""Guard one supervised 600-slot display sample. One admission per process.
--cpu records provenance only. Native requires explicitly reviewed --preflight and --pin.
"""
import argparse
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import resource
import subprocess
import sys
import time
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import build
import guard as g

check = g.check
N = 600


def distribution(values):
    ordered = sorted(values)
    def q(p):
        j = p*(len(ordered)-1)
        i = int(j)
        return ordered[i]+(j-i)*(ordered[math.ceil(j)]-ordered[i])
    return dict(median=q(.5), p95=q(.95), p99=q(.99), maximum=ordered[-1])


def telemetry(text, scene, width, pid, points):
    header, raw, marker = text.splitlines()
    check(header.split() == ["PACE",scene,str(width),str(points),str(pid)] and marker == "PASS pace",
          "Process identity")
    frames = json.loads(raw)
    check(len(frames) == N, "Missing frame slots")
    start, last_time = 0., 0.
    stamps, missing = [], []
    poses = []
    for i, f in enumerate(frames):
        check(all(type(v) in (int,float) and math.isfinite(v)
                  for v in [v for k,v in f.items() if k != "pose"]+f["pose"]), "Invalid number")
        check(f["slot"] == i and f["anchor"] == ([138,168] if scene == "room" else [90,49])[i//300]
              and f["width"] == width and f["height"] == width*9//16 and len(f["pose"]) == 16,
              "View mismatch")
        check(0 < f["visible"] <= points and 0 < f["area"] <= 48_000_000 and 0 < f["scale"] <= 1 and
              0 < f["peakRSS"] <= g.LIMIT and 0 < f["allocated"] <= g.LIMIT, "Resource bound")
        check(start < f["began"] <= f["drawable"] <= f["encoded"] <= f["submitted"] < f["completed"] and
              0 < f["gpuStart"] < f["gpuEnd"] and f["projectionMS"] > 0 and f["sortMS"] > 0 and
              f["projectionMS"]+f["sortMS"] <= 1000*(f["encoded"]-f["drawable"])+0.001 and
              f["submitted"] <= f["callback"], "Invalid clocks")
        start = f["began"]
        value = f["presented"]
        if value == 0:
            missing.append(i)
        else:
            check(value > last_time and start <= value <= f["callback"], "Invalid presentation")
            last_time = value
            stamps.append(value)
        poses.append(tuple(f["pose"]))
    check(len(set(poses)) == N and len(stamps) >= 2, "Static flight or insufficient presentations")
    def sample(rows):
        shown = sum(f["presented"] > 0 for f in rows)
        duration = max(max(f["completed"],f["callback"]) for f in rows)-rows[0]["began"]
        return dict(shown=shown, seconds=duration, fps=shown/duration)
    whole = sample(frames)
    windows = [sample(frames[k:k+150]) for k in range(0,N,150)]
    worst = min(w["fps"] for w in [whole]+windows)
    summary = dict(whole=whole, windows=windows, dropped=missing, meets30=worst >= 30, meets15=worst >= 15,
                   trajectory=sha256(json.dumps(poses,separators=(",",":")).encode()).hexdigest(),
                   presentation_ms=distribution([1000*(b-a) for a,b in zip(stamps,stamps[1:])]),
                   peak_rss=max(r["peakRSS"] for r in frames), peak_allocated=max(r["allocated"] for r in frames),
                   peak_area=max(r["area"] for r in frames), lowest_scale=min(r["scale"] for r in frames))
    for name, a, b in (("gpu_command_ms","gpuStart","gpuEnd"), ("completion_ms","began","completed"),
                       ("drawable_ms","began","drawable"), ("encode_ms","drawable","encoded")):
        summary[name] = distribution([1000*(r[b]-r[a]) for r in frames])
    for key in ("projectionMS","sortMS"):
        summary[key] = distribution([r[key] for r in frames])
    return summary


def inventory(args):
    source = args.package.resolve(strict=True)
    check(g.verified_file(source/"receipt.json") == args.package_pin, "Unreviewed package")
    rec = json.loads((source/"receipt.json").read_bytes())
    check(rec["status"] == "PASS" and rec["generator"] == g.verified_file(HERE/"build.py") and
          g.verified_file(source/"check.json") == rec["checks"], "Package provenance")
    expected = build.sources(rec["training"], {s:rec["raw_reads"][s] for s in ("room","kitchen")})
    check({name:sha256(text.encode()).hexdigest() for name,text in expected.items()} == rec["sources"] ==
          {p.name:g.verified_file(p) for p in (source/"src").iterdir()}, "Source drift")
    target = (args.installed or source/"Build").resolve(strict=True)
    proof = g.inventory(argparse.Namespace(build=target, binary_sha256=rec["binary"],
                                          synthetic=None, bench=(args.scene,str(args.width))))
    check(g.verified_file(target/"Checks/sha256.txt") == rec["inventory"] and proof["pins"] == rec["pins"] and
          all(proof["files"]["Library/"+k] == pin for k,pin in rec["library"].items()), "App identity")
    size = (target/"Library"/(args.scene+".bin")).stat().st_size
    check(0 < size <= 400000*64 and size%64 == 0, "Model size")
    proof.update(package=args.package_pin, swift_pacing=g.verified_file(HERE/"Pacing.swift"),
                 supervisor=g.verified_file(Path(__file__).resolve()),
                 job=dict(mode="pace", scene=args.scene, width=args.width, height=args.width*9//16,
                          slots=N, points=size//64, trial=args.trial, target=30, submit_hz=36))
    return proof


def run(args, root, report):
    proof = report["inventory"]
    check(args.attest_m4 and args.pin and g.verified_file(args.preflight) == args.pin and
          json.loads(args.preflight.read_bytes()) == dict(status="PASS",cpu=True,inventory=proof), "Preflight")
    log, err = root/"display.log", root/"stderr.log"
    report.update(preflight=args.pin, lock_events=[], gpu_gate_attempts=[], executed=0, samples=[],
                  argv=[str(Path(proof["build"])/g.BIN),"--pace",args.scene,str(args.width)])
    with patch.object(g.admission,"CEILING",15), g.lease.lease(report["lock_events"],check=g.guard.host_guard) as fd:
        gate = g.guard.admission(report,settle_seconds=4)
        report["gate"] = gate
        g.admission.verify_interval(gate["confirmations"])
        check(gate["ceiling"] == 15 and len(gate["confirmations"]) == 2 and all(
            0 <= v["utilization_pct"] <= 15 for v in gate["confirmations"]), "GPU gate")
        env = dict(PATH="/usr/bin:/bin:/usr/sbin:/sbin",HOME=str(Path.home()),SPLAT_LEASE_FD=str(fd),
                   SPLAT_LEASE_PID=str(os.getpid()))
        try:
            with log.open("xb") as out, err.open("xb") as stderr, subprocess.Popen(
                    report["argv"], cwd=g.ROOT, env=env, stdout=out, stderr=stderr, pass_fds=(fd,)) as child:
                report.update(pid=child.pid,executed=1,started=g.lease.utc_now())
                until = time.monotonic()+proof["deadline_seconds"]
                try:
                    while child.poll() is None:
                        left = until-time.monotonic()
                        check(left > 0,"Deadline")
                        try:
                            child.wait(timeout=min(3,left))
                        except subprocess.TimeoutExpired:
                            report["samples"].append(dict(utc=g.lease.utc_now(),host=g.guard.host_guard()))
                except BaseException:
                    if child.poll() is None:
                        child.kill()
                    child.wait()
                    raise
                finally:
                    report.update(exit_code=child.returncode,completed=g.lease.utc_now())
        finally:
            report["children_peak_rss"] = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
            report["after"] = g.guard.host_guard()
        check(child.returncode == 0 and 0 < report["children_peak_rss"] <= g.LIMIT and report["samples"],
              "Exit or runtime bound")
    check(report["lock_events"][-1]["event"] == "owner_closed" and inventory(args) == proof, "Closure")
    report.update(stdout=g.verified_file(log),stderr=g.verified_file(err))
    report["display"] = telemetry(log.read_text(),args.scene,args.width,child.pid,proof["job"]["points"])
    report["qualification"] = "PASS_30" if report["display"]["meets30"] else "BELOW_30"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--package", type=Path, required=True)
    p.add_argument("--package-pin",required=True)
    p.add_argument("--installed", type=Path)
    p.add_argument("--scene", choices=["room","kitchen"], required=True)
    p.add_argument("--width",type=int,choices=[1280,640],required=True)
    p.add_argument("--trial",type=int,choices=[1,2],required=True)
    p.add_argument("--out",type=Path,required=True)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--cpu",action="store_true")
    mode.add_argument("--preflight",type=Path)
    p.add_argument("--pin")
    p.add_argument("--attest-m4",action="store_true")
    args = p.parse_args()
    os.umask(0o077)
    args.out.mkdir(mode=0o700)
    root = args.out.resolve(strict=True)
    result = dict(status="FAIL",cpu=args.cpu)
    try:
        result["inventory"] = inventory(args)
        if args.cpu:
            check(not args.attest_m4 and not args.pin,"CPU call")
        else:
            run(args, root, result)
        result["status"] = "PASS"
    except Exception as exc:
        result["error"] = str(exc)
        if result.get("executed") == 0 and str(exc).startswith("GPU admission did not obtain"):
            result["status"] = "INCOMPLETE"
        raise
    finally:
        g.lease.atomic_json(root/"receipt.json",result)


if __name__ == "__main__":
    main()
