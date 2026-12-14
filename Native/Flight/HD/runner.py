"""Offscreen or interactive 0.66 guard. CPU preflight never launches Metal."""
import argparse
import json
import os
from pathlib import Path
import platform
import resource
import subprocess
import sys
import time
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import hd
import supervise
from supervise import g, check


def unlocked():
    data = subprocess.check_output(["/usr/sbin/ioreg","-n","Root","-d1"],timeout=10,text=True)
    return '"kCGSSessionOnConsoleKey"=Yes' in data and '"CGSSessionScreenIsLocked"=Yes' not in data


def validate_options(args):
    check(args.width in hd.BENCH and args.experimental_4k == (args.width==3840),
          "4K requires explicit opt-in")
    check((args.mode=="bench" and args.hz is None) or
          (args.mode=="pace" and args.width in hd.DISPLAY and args.hz in (36,72)),
          "Interactive output or rate not supported")


def inventory(args):
    validate_options(args)
    package = args.package.resolve(strict=True)
    target = (args.installed or package/"Build").resolve(strict=True)
    rec = hd.verify(package,args.package_pin,target)
    check(sys.version_info[:2]==(3,13) and platform.machine()=="arm64" and
          subprocess.check_output(["/usr/sbin/sysctl","-n","machdep.cpu.brand_string"],text=True,
                                  timeout=10).strip()=="Apple M4", "Not the reviewed M4 host")
    inv=hd.check.inventory(target,rec["library"])
    check((inv["version"],inv["build"])==("0.66","605"),"Wrong package")
    files = {p:g.verified_file(target/p) for p in
             [g.BIN,"Splat Apple.app/Contents/Info.plist",*sorted("Library/"+n for n in rec["library"])]}
    check((target/"Checks/sha256.txt").read_text().splitlines()==[v+"  "+k for k,v in files.items()],
          "Build checksums differ")
    paths = {Path(m.__file__).resolve() for m in tuple(sys.modules.values()) if getattr(m,"__file__",None)}
    paths.update(hd.PACING.parent.glob("*.swift"))
    paths.update([hd.PACING.parent/"build.sh",hd.PACING/"Pacing.swift",hd.PACING/"Probe.swift"])
    sources={str(p.relative_to(g.ROOT)):g.verified_file(p) for p in sorted(paths)
             if p.is_relative_to(g.ROOT) and p.suffix in (".swift",".sh",".py")}
    check("mlx.core" not in sys.modules and "Native/Flight/HD/runner.py" in sources and
          "Native/Flight/guard.py" in sources, "Unexpected runtime")
    size=(target/"Library"/(args.scene+".bin")).stat().st_size
    check(size==350000*64,"Model size")
    job=dict(mode=args.mode,scene=args.scene,width=args.width,height=args.width*9//16,
             points=size//64,trial=args.trial,experimental_4k=args.experimental_4k)
    if args.mode=="pace":
        job.update(slots=600,submit_hz=args.hz,target=60 if args.hz==72 else 30)
    else:
        job.update(route="wide",warmups=12,frames=180)
    return dict(build=str(target),package=args.package_pin,job=job,files=files,
                pins=g.verified_file(target/"Checks/Pins.swift"),sources=sources,python=sys.version,
                platform=platform.platform(),gpu_ceiling=15,minimum_free_pct=20,max_bytes=g.LIMIT,
                deadline_seconds=240)


def telemetry(text,scene,width,pid,points,hz):
    result=hd.selected.motion(supervise.telemetry,text,scene,width,pid,points)
    rows=json.loads(text.splitlines()[1])
    check(all(f["submitHz"]==hz for f in rows),"Wrong submission rate")
    result["meets60"]=min(v["fps"] for v in [result["whole"]]+result["windows"])>=60
    result["over_budget"]={}
    for goal in (30,60):
        times=[f["presented"] for f in rows if f["presented"]>0]
        result["over_budget"][str(goal)]=dict(
            completion=sum(f["completed"]-f["began"]>1/goal for f in rows),
            presentation=sum(b-a>1/goal for a,b in zip(times,times[1:])))
    return result


def present(args, root, report):
    proof = report["inventory"]
    check(args.attest_m4 and args.pin and g.verified_file(args.preflight) == args.pin and
          json.loads(args.preflight.read_bytes()) == dict(status="PASS",cpu=True,inventory=proof), "Preflight")
    log, err = root/"display.log", root/"stderr.log"
    report.update(preflight=args.pin, lock_events=[], gpu_gate_attempts=[], executed=0, samples=[],
                  argv=[str(Path(proof["build"])/g.BIN),"--pace",args.scene,str(args.width),str(args.hz)])
    check(unlocked(), "Display unavailable before admission")
    with patch.object(g.admission,"CEILING",15), g.lease.lease(report["lock_events"],check=g.guard.host_guard) as fd:
        gate = g.guard.admission(report,settle_seconds=4)
        report["gate"] = gate
        g.admission.verify_interval(gate["confirmations"])
        check(gate["ceiling"] == 15 and len(gate["confirmations"]) == 2 and all(
            0 <= v["utilization_pct"] <= 15 for v in gate["confirmations"]), "GPU gate")
        check(unlocked(),"Display locked during admission")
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
    report["display"] = telemetry(log.read_text(),args.scene,args.width,child.pid,proof["job"]["points"],args.hz)
    report["qualification"] = "PASS_60" if report["display"]["meets60"] else (
        "PASS_30" if report["display"]["meets30"] else "BELOW_30")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--package", type=Path, required=True)
    p.add_argument("--package-pin",required=True)
    p.add_argument("--installed", type=Path)
    p.add_argument("--scene", choices=["room","kitchen"], required=True)
    p.add_argument("--mode",choices=["bench","pace"],required=True)
    p.add_argument("--width",type=int,choices=hd.BENCH,required=True)
    p.add_argument("--hz",type=int,choices=[36,72])
    p.add_argument("--experimental-4k",action="store_true")
    p.add_argument("--trial",type=int,choices=[1,2],required=True)
    p.add_argument("--out",type=Path,required=True)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--cpu",action="store_true")
    mode.add_argument("--preflight",type=Path)
    p.add_argument("--pin")
    p.add_argument("--attest-m4",action="store_true")
    args = p.parse_args()
    validate_options(args)
    args.synthetic = None
    args.bench = (args.scene,str(args.width))
    os.umask(0o077)
    args.out.mkdir(mode=0o700)
    root = args.out.resolve(strict=True)
    result = dict(status="FAIL",cpu=args.cpu)
    try:
        result["inventory"] = inventory(args)
        if args.cpu:
            check(not args.attest_m4 and not args.pin,"CPU call")
        elif args.mode == "pace":
            present(args, root, result)
        else:
            with patch.object(g,"inventory",inventory):
                g.supervise(args,result,root)
            stats = json.loads((root/"frames/stats.json").read_bytes())
            check(stats["points"] == result["inventory"]["job"]["points"],"Model size drift")
            result["offscreen"] = {k:stats[k] for k in ("fps","p95_ms","p99_ms","max_ms")}
            result["offscreen"]["minimum_scale"] = min(stats["attenuation"])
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
