"""Run a single signed display tour or eight independent guarded benchmarks.

From Phases/active on the reviewed M4, use the source-bound Python 3.13:
  python -B Native/Flight/tourguard.py --tour --cpu --build BUILD --binary-sha256 HASH --out NEW_CPU
  python -B Native/Flight/tourguard.py --tour --attest-m4 --preflight NEW_CPU/receipt.json \
      --pin CPU_RECEIPT_SHA --build BUILD --binary-sha256 HASH --out NEW_RUN
Replace --tour with --sequence in both commands for the benchmark series.
No tour or benchmark runs in --cpu mode. One fresh retry at most per job,
only after exhausted utilization checks with zero child processes.
"""
import argparse
import json
import math
import os
from pathlib import Path
import resource
import subprocess
import sys
import time
from unittest.mock import patch

import guard as g

ORDER = [("room","1280"), ("kitchen","1280"), ("room","640"), ("kitchen","640")]
ORDER += ORDER[::-1]
BUSY = "GPU admission did not obtain two consecutive readings at or below 15%"


def telemetry(lines):
    """Keep all 120 requested slots. Only positive timestamps denote presentations."""
    first, second, result = lines.splitlines()
    g.check(result == "PASS tour", "Missing tour completion")
    previous_start = previous_shown = 0.
    summary = {}
    for scene, line in zip(("room","kitchen"), (first,second)):
        label, actual, count, width, rate, raw, bounds = line.split(maxsplit=6)
        stamps = json.loads(raw)
        span = json.loads(bounds)
        g.check((label,actual,count,width) == ("DISPLAY",scene,"120","1280") and
                isinstance(stamps,list) and len(stamps) == 120 and
                isinstance(span,list) and len(span) == 2 and
                all(type(t) in (float,int) and math.isfinite(t) and t >= 0 for t in stamps+span),
                "Display timestamps, dimensions or order differ")
        start,end = span
        shown = [t for t in stamps if t > 0]
        missed = [i for i,t in enumerate(stamps) if t == 0]
        g.check(previous_start < start < end and all(start <= t <= end for t in shown) and
                (not shown or previous_shown < shown[0]) and
                all(a < b for a,b in zip(shown, shown[1:])), "Nonmonotone or unbounded display times")
        fps = len(shown)/(end-start)
        g.check(math.isclose(fps,float(rate),rel_tol=1e-9), "Displayed frame rate differs")
        intervals = [1000*(b-a) for a,b in zip(shown, shown[1:])]
        ordered = sorted(intervals)
        def quantile(p):
            if not ordered:
                return None
            j = p*(len(ordered)-1)
            i = int(j)
            return ordered[i]+(j-i)*(ordered[math.ceil(j)]-ordered[i])
        summary[scene] = dict(width=1280, height=720, slots=120, presentations=len(shown),
                              drops=len(missed), dropped_slots=missed, timestamps=stamps, wall=span,
                              duration_seconds=end-start, fps=fps, meets_15_fps=fps >= 15,
                              intervals_ms=intervals, median_ms=quantile(.5), p95_ms=quantile(.95),
                              p99_ms=quantile(.99), max_ms=max(intervals,default=None))
        previous_start = start
        if shown:
            previous_shown = shown[-1]
    return summary


def inventory(args):
    # Reuse signed app, hardware, library and source verification. Only the job envelope differs.
    item = g.inventory(argparse.Namespace(build=args.build, binary_sha256=args.binary_sha256,
                                          synthetic=None, bench=ORDER[0]))
    item["job"] = dict(mode="tour", slots_per_scene=120, width=1280, height=720, minimum_display_fps=15) if args.tour else dict(
        mode="sequence", ordered_jobs=[list(pair) for pair in ORDER], yield_seconds=5)
    return item


def tour(args, proof, folder, report):
    out = folder/"display.log"
    err = folder/"stderr.log"
    report.update(lock_events=[], gpu_gate_attempts=[], executed=0, argv=[str(Path(proof["build"])/g.BIN),"--tour"])
    with patch.object(g.admission, "CEILING", 15), g.lease.lease(report["lock_events"], check=g.guard.host_guard) as fd:
        gate = g.guard.admission(report, settle_seconds=4)
        report["gate"] = gate
        g.admission.verify_interval(gate["confirmations"])
        g.check(gate["ceiling"] == 15 and len(gate["confirmations"]) == 2 and
                all(0 <= r["utilization_pct"] <= 15 for r in gate["confirmations"]), "Utilization gate")
        env = dict(PATH="/usr/bin:/bin:/usr/sbin:/sbin", HOME=str(Path.home()), SPLAT_LEASE_FD=str(fd),
                   SPLAT_LEASE_PID=str(os.getpid()))
        try:
            with out.open("xb") as stdout, err.open("xb") as stderr, subprocess.Popen(
                    report["argv"], pass_fds=(fd,), env=env, cwd=g.ROOT, stdout=stdout, stderr=stderr) as child:
                report.update(pid=child.pid, executed=1, started=g.lease.utc_now())
                try:
                    child.wait(timeout=proof["deadline_seconds"])
                except BaseException:
                    child.kill()
                    child.wait()
                    raise
                finally:
                    report.update(exit_code=child.returncode, completed=g.lease.utc_now())
        finally:
            report["children_peak_rss"] = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
            report["after"] = g.guard.host_guard()
        g.check(child.returncode == 0 and 0 < report["children_peak_rss"] <= g.LIMIT, "Tour exit or RSS")
    g.check(report["lock_events"][-1]["event"] == "owner_closed" and inventory(args) == proof, "Tour provenance")
    report.update(stdout=g.verified_file(out), stderr=g.verified_file(err))
    report["display"] = telemetry(out.read_text())
    g.check(all(v["meets_15_fps"] for v in report["display"].values()), "Below 15 displayed fps")


def bench(args, root, pair, folder, preflight=None):
    argv = [sys.executable,"-B",str(g.HERE/"guard.py"),"--build",str(args.build.resolve()),
            "--binary-sha256",args.binary_sha256,"--out",str(folder),"--bench",*pair]
    if preflight:
        argv += ["--attest-m4","--preflight",str(preflight[0]),"--pin",preflight[1]]
    else:
        argv.append("--cpu")
    log = root/(folder.name+".log")
    with log.open("xb") as stream:
        child = subprocess.run(argv, cwd=g.ROOT, stdout=stream, stderr=subprocess.STDOUT)
    path = folder/"receipt.json"
    record = json.loads(path.read_bytes())
    g.check((child.returncode == 0) == (record["status"] == "PASS"), "Controller exit")
    return record, g.verified_file(path)


def preflights(args, root, proof):
    receipts = {}
    if args.sequence:
        for pair in ORDER[:4]:
            key = "-".join(pair)
            record, pin = bench(args, root, pair, root/key)
            job = record["inventory"]["job"]
            g.check(record["status"] == "PASS" and record["cpu"] and
                    job["scene"] == pair[0] and job["width"] == int(pair[1]) and
                    record["inventory"]["files"] == proof["files"], "Wrong benchmark preflight")
            receipts[key] = pin
    return receipts


def run(args, root, proof, report):
    g.check(args.attest_m4 and args.pin and g.verified_file(args.preflight) == args.pin, "Unreviewed CPU receipt")
    cpu = json.loads(args.preflight.read_bytes())
    g.check(cpu["status"] == "PASS" and cpu["cpu"] and cpu["inventory"] == proof, "Preflight mismatch")
    report.update(preflight=args.pin, attempts=[])
    for i, pair in enumerate([None] if args.tour else ORDER, 1):
        key = "tour" if args.tour else "-".join(pair)
        if pair:
            previous = args.preflight.parent/key/"receipt.json", cpu["receipts"][key]
            g.check(g.verified_file(previous[0]) == previous[1], "Changed CPU member")
        for attempt in (1,2):
            if report["attempts"]:
                time.sleep(5)
            name = f"{i:02d}-{key}-{attempt}"
            folder = root/name
            if args.tour:
                folder.mkdir(mode=0o700)
                record = dict(status="FAIL")
                try:
                    tour(args, proof, folder, record)
                    record["status"] = "PASS"
                except Exception as exc:
                    record["error"] = str(exc)
                    if str(exc) == BUSY and record.get("executed") == 0:
                        record["status"] = "INCOMPLETE"
                finally:
                    g.lease.atomic_json(folder/"receipt.json", record)
                pin = g.verified_file(folder/"receipt.json")
            else:
                record, pin = bench(args, root, pair, folder, previous)
            report["attempts"].append(dict(name=name, status=record["status"], sha256=pin))
            print(name, record["status"], pin, flush=True)
            g.check(record["lock_events"][-1]["event"] == "owner_closed", "Lease closure")
            if record["status"] == "PASS":
                g.check(record["executed"] == 1 and record["exit_code"] == 0, "Incomplete worker")
                break
            g.check(attempt == 1 and record["status"] == "INCOMPLETE" and record["executed"] == 0 and
                    record["error"] == BUSY and len(record["gpu_gate_attempts"][0]) == 12 and
                    all(type(r["utilization_pct"]) is int and 0 <= r["utilization_pct"] <= 100
                        for r in record["gpu_gate_attempts"][0]), "Stopped after nonretryable worker or admission")
    g.check(inventory(args) == proof, "Post-run inventory changed")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--build", type=Path, required=True)
    cli.add_argument("--binary-sha256", required=True)
    cli.add_argument("--out", type=Path, required=True)
    job = cli.add_mutually_exclusive_group(required=True)
    job.add_argument("--tour", action="store_true")
    job.add_argument("--sequence", action="store_true")
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--cpu", action="store_true")
    mode.add_argument("--preflight", type=Path)
    cli.add_argument("--pin")
    cli.add_argument("--attest-m4", action="store_true")
    args = cli.parse_args()
    os.umask(0o077)
    args.out.mkdir(mode=0o700)
    root = args.out.resolve(strict=True)
    report = dict(cpu=args.cpu, status="FAIL")
    try:
        proof = inventory(args)
        report["inventory"] = proof
        if args.cpu:
            g.check(not args.attest_m4 and not args.pin, "No native flags at preflight")
            report["receipts"] = preflights(args, root, proof)
        else:
            run(args, root, proof, report)
        report["status"] = "PASS"
    except Exception as exc:
        report["error"] = str(exc)
        if report.get("attempts") and report["attempts"][-1]["status"] == "INCOMPLETE":
            report["status"] = "INCOMPLETE"
        raise
    finally:
        g.lease.atomic_json(root/"receipt.json", report)


if __name__ == "__main__":
    main()
