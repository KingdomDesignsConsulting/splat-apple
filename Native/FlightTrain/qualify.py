"""Isolated Flight learner controller. Always give --out a fresh directory.

python -B Native/FlightTrain/qualify.py --cpu --out BUILD
python -B Native/FlightTrain/qualify.py --preflight BUILD/receipt.json --pin SHA --attest-m4 --out NEW

The second command is native and needs separate authorization after CPU review.
The CPU route never opens a Metal device. No training, development or final images.
"""
import argparse
import json
import os
from pathlib import Path
import platform
import re
import resource
import subprocess
import sys
import time
from unittest.mock import patch

import oracle as o
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0,str(ROOT/"Native/Flight"))
import guard as g

SHADER = HERE/"Train.metal"
ORDER = ("fullA","prefix","suffix","fullB")
KERNELS = ["project_rows","cover_tiles","forward_rgb","pullback","accumulate_rows","optimize_rows"]
PER_FRAME = 4*o.FRAME
HEADER = "Flight-561-v1 {fixture} {shader} step={step}/10 batch=5\n"
SWIFT = HERE/"Train.swift"
LIMIT = 13 << 30
SCHEMA = "FlightTrain-v1"
check = o.check


def digest(path):
    return g.verified_file(path)


def source_inventory():
    paths = {Path(m.__file__).resolve() for m in tuple(sys.modules.values()) if getattr(m,"__file__",None)}
    paths.update([HERE/"emulate.py",HERE/"qualify.py",ROOT/"Native/Flight/learn.cpp",SWIFT,SHADER])
    return {str(p.relative_to(ROOT)):digest(p) for p in sorted(paths)
            if p.is_relative_to(ROOT) and p.suffix in (".py",".metal",".swift",".cpp")}


def command(args,expected=0):
    run = subprocess.run(list(map(str,args)),capture_output=True,timeout=90,cwd=ROOT)
    check(run.returncode==expected,f"Command failed {args}: {run.stderr.decode(errors='replace')[:2000]}")
    return run.stdout.decode(),run.stderr.decode()


def checked_host():
    host = command(["/usr/sbin/sysctl","-n","machdep.cpu.brand_string"])[0].strip()
    check(host=="Apple M4" and sys.version_info[:2]==(3,13) and sys.flags.dont_write_bytecode and
          platform.machine()=="arm64" and "mlx.core" not in sys.modules,"Expected reviewed M4 CPU environment")
    return dict(host=host,system=platform.platform(),python=sys.version,numpy=np.__version__)


def binary_checks(binary,fixture):
    command(["/usr/bin/codesign","--verify","--strict",binary])
    check(command(["/usr/bin/lipo","-archs",binary])[0].strip()=="arm64","Unexpected architecture")
    output,error = command([binary,"--cpu",fixture,SHADER])
    info = json.loads(output)
    info.pop("pid")
    rows = np.frombuffer(fixture.read_bytes(),"<f4",count=o.N*16).reshape(o.N,16)
    expected = sorted(range(o.N),key=lambda i:(rows[i,2],-i))
    check(not error and info==dict(fixture=digest(fixture),shader=digest(SHADER),mode="--cpu",
          inputModel=o.hash_bytes(rows.tobytes()),order=expected,kernels=KERNELS),"Host fixture or depth order")
    return info


def cpu(root,report):
    report["environment"] = checked_host()
    o.preflight(ROOT,root/"oracle")
    fixture = root/"oracle/fixture.bin"
    binary = root/"trainer"
    command(["/usr/bin/xcrun","swiftc","-O","-parse-as-library","-module-cache-path",root/"cache",
             "-target","arm64-apple-macosx15.0","-sdk",
             command(["/usr/bin/xcrun","--sdk","macosx","--show-sdk-path"])[0].strip(),
             SWIFT,"-o",binary])
    command(["/usr/bin/codesign","--force","--sign","-","--timestamp=none",binary])
    report["swift"] = command(["/usr/bin/xcrun","swiftc","--version"])[0].strip()
    report["host"] = binary_checks(binary,fixture)
    emulation,stderr = command([sys.executable,"-B",HERE/"emulate.py","--root",ROOT])
    check("PASS 4 mutated trace refusals" in emulation and not stderr,"CPU kernel simulation failed")
    report["emulation"] = emulation
    negatives = []
    for label,src in (("fixture",fixture),("shader",SHADER)):
        damaged = root/("corrupt-"+label)
        data = bytearray(src.read_bytes())
        data[-1] ^= 1
        with damaged.open("xb") as f:
            f.write(data)
        _,message = command([binary,"--cpu",damaged if label=="fixture" else fixture,
                             damaged if label=="shader" else SHADER],1)
        check("identity" in message,"Wrong rejection")
        negatives.append(label)
    # The host checks the authenticated header before requesting any lease/device.
    # Use an independent fresh CPU model and mutate SHA, stage, identity and position.
    check("SPLAT_LEASE_FD" not in os.environ,"No lease expected during preflight")
    good = HEADER.format(fixture=digest(fixture),shader=digest(SHADER),step=5).encode()+fixture.read_bytes()[:o.N*64]
    for name,payload,pin,expected in [
        ("checksum",good[:-1]+bytes([good[-1]^1]),o.hash_bytes(good),"identity"),
        ("stage",good.replace(b"step=5/",b"step=4/",1),None,"identity"),
        ("binding",good.replace(digest(fixture).encode(),b"0"*64,1),None,"identity"),
        ("position",good[:-o.N*64]+bytes([good[-o.N*64]^1])+good[-o.N*64+1:],None,"invalid")]:
        example = root/("reject-"+name)
        with example.open("xb") as stream:
            stream.write(payload)
        rejected = root/("refused-"+name)
        _,message = command([binary,"--suffix",fixture,SHADER,rejected,example,pin or o.hash_bytes(payload)],1)
        check(message.strip()=="Flight training: "+expected and not os.path.lexists(rejected),"Wrong checkpoint rejection")
        negatives.append(name)
    report.update(negative=negatives,binary=digest(binary),oracle=digest(root/"oracle/oracle.json"),
                  jobs=ORDER,sources=source_inventory(),gpu_ceiling=15,settle_seconds=4,yield_seconds=5,
                  min_free_pct=20,deadline=240,limit_bytes=LIMIT)
    check("mlx.core" not in sys.modules,"Unexpected GPU import")


def payload(trace,frame):
    start = frame*PER_FRAME+4*(o.P*4+8*o.N)
    return trace[start:start+o.N*64]


def compare_worker(root,info,job,frames,initial,proof):
    first,last = (6,10) if job=="suffix" else (1,5) if job=="prefix" else (1,10)
    check(info["device"]=="Apple M4" and info["mode"]=="--"+("full" if job.startswith("full") else job)
          and info["inputModel"]==o.hash_bytes(initial) and
          all(info[k]==proof["host"][k] for k in ("fixture","shader","kernels","order")),
          "Worker identity")
    samples = info["samples"]
    check([s["step"] for s in samples]==list(range(first,last+1)) and
          all(0<s["allocated"]<=LIMIT and 0<s["rss"]<=LIMIT for s in samples),"Frame resource evidence")
    final = root/"result"
    check({f.name for f in final.iterdir()}=={"trace.bin","checkpoint.bin"},"Unexpected output inventory")
    trace = o.verified(final/"trace.bin",info["trace"])
    checkpoint = o.verified(final/"checkpoint.bin",info["checkpoint"])
    metrics = o.assess(trace,frames[first-1:last])
    header = HEADER.format(fixture=info["fixture"],shader=info["shader"],step=last).encode()
    check(checkpoint==header+payload(trace,last-first),"Checkpoint differs from endpoint state")
    previous = initial
    losses = []
    target = np.frombuffer(o.verified(root.parent/"fixture.bin",info["fixture"]),"<f4",offset=o.N*64).reshape(-1,3)
    for i in range(last-first+1):
        frame = np.frombuffer(trace,dtype="<f4",count=o.P*4,offset=i*PER_FRAME).reshape(-1,4)
        losses.append(float(.5*np.square(frame[:,:3].astype(float)-target).sum()))
        state = payload(trace,i)
        check((state!=previous)==((i+first)%5==0),"Update schedule mismatch")
        before = np.frombuffer(previous,"<f4").reshape(o.N,16)
        after = np.frombuffer(state,"<f4").reshape(o.N,16)
        check(np.array_equal(before[:,:4],after[:,:4]) and np.array_equal(before[5:8],after[5:8]),
              "Position or excluded row mutation")
        previous = state
    return dict(metrics=metrics,losses=losses),trace,checkpoint


def execute(root,job,report,proof,binary,fixture,resume):
    argv = [binary,"--"+("full" if job.startswith("full") else job),fixture,SHADER,root/"result"]
    if resume:
        argv += list(resume)
    report.update(job=job,argv=list(map(str,argv)),lock_events=[],gpu_gate_attempts=[],executed=0)
    with patch.object(g.admission,"CEILING",15), g.lease.lease(report["lock_events"],check=g.guard.host_guard) as fd:
        gate = g.guard.admission(report,settle_seconds=4)
        report["gate"] = gate
        g.admission.verify_interval(gate["confirmations"])
        check(gate["ceiling"]==15 and len(gate["confirmations"])==2 and
              all(0<=r["utilization_pct"]<=15 for r in gate["confirmations"]),"Admission")
        check(digest(binary)==proof["binary"] and source_inventory()==proof["sources"],"Source change")
        env = dict(PATH="/usr/bin:/bin:/usr/sbin:/sbin",HOME=str(Path.home()),SPLAT_LEASE_FD=str(fd),
                   SPLAT_LEASE_PID=str(os.getpid()))
        try:
            with (root/"stdout.json").open("xb") as stdout,(root/"stderr.log").open("xb") as stderr, \
                    subprocess.Popen(argv,cwd=ROOT,env=env,pass_fds=(fd,),stdout=stdout,stderr=stderr) as child:
                report.update(pid=child.pid,executed=1,start=g.lease.utc_now())
                try:
                    child.wait(timeout=240)
                except BaseException:
                    child.kill()
                    child.wait()
                    raise
                finally:
                    report.update(exit_code=child.returncode,end=g.lease.utc_now())
        finally:
            report["after"] = g.guard.host_guard()
            report["peak_children_rss"] = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
        check(child.returncode==0 and 0<report["peak_children_rss"]<=LIMIT,"Worker exit or RSS")
    check(report["lock_events"][-1]["event"]=="owner_closed","Lease closure")
    report.update(stdout=digest(root/"stdout.json"),stderr=digest(root/"stderr.log"))
    stats = json.loads((root/"stdout.json").read_bytes())
    check(stats["pid"]==report["pid"],"Worker PID mismatch")
    return stats


def quiet_screen(rows):
    # No lease is held while waiting for two consecutive quiet observations.
    for probe in range(1,121):
        code,output,_ = g.admission.command(["/usr/sbin/ioreg","-r","-c","AGXAccelerator","-d","1"],timeout=10)
        values = [int(v) for v in re.findall(r'"Device Utilization %"\s*=\s*(\d+)',output)]
        check(code==0 and values and all(0<=v<=100 for v in values),"Unavailable utilization")
        rows.append(dict(utc=g.lease.utc_now(),utilization_pct=max(values)))
        if len(rows)>=2 and max(r["utilization_pct"] for r in rows[-2:])<=15:
            g.admission.verify_interval(rows[-2:])
            return
        time.sleep(2.2)
    raise g.lease.AdmissionBusy("No quiet interval")


def attempt(root,job,worker,proof,binary,fixture,resume,report):
    try:
        return execute(root,job,worker,proof,binary,fixture,resume)
    except RuntimeError as exc:
        attempts = worker.get("gpu_gate_attempts",[[]])
        if not (str(exc)=="GPU admission did not obtain two consecutive readings at or below 15%" and
                worker.get("executed")==0 and not report.get("busy") and
                len(attempts)==1 and len(attempts[0])==12 and worker["lock_events"][-1]["event"]=="owner_closed" and
                all(type(r["utilization_pct"]) is int and 0<=r["utilization_pct"]<=100 for r in attempts[0])):
            raise
        # Preserve the original attempt before any outside-lease probing.
        worker.update(error=str(exc),status="INCOMPLETE")
        path=root/"busy.json"
        g.lease.atomic_json(path,worker)
        report["busy"]=dict(job=job,sha256=digest(path),probes=[])
        time.sleep(5)
        quiet_screen(report["busy"]["probes"])
        worker.clear()
        worker.update(status="FAIL",preflight=report["preflight"])
        return execute(root,job,worker,proof,binary,fixture,resume)


def run(root,args,report):
    path = args.preflight.resolve(strict=True)
    check(args.attest_m4 and args.pin,"Require reviewed CPU receipt and native clearance")
    proof = json.loads(o.verified(path,args.pin))
    build = path.parent
    binary = build/"trainer"
    src = build/"oracle/fixture.bin"
    rows,target = o.fixture(ROOT)
    blob = rows.tobytes()+target.tobytes()
    check(proof["status"]=="PASS" and proof["schema"]==SCHEMA and proof["cpu"] and
          proof["environment"]==checked_host() and proof["sources"]==source_inventory() and
          proof["jobs"]==list(ORDER) and proof["binary"]==digest(binary) and
          proof["oracle"]==digest(build/"oracle/oracle.json") and o.verified(src,proof["host"]["fixture"])==blob
          and binary_checks(binary,src)==proof["host"],"Preflight differs")
    fixture = root/"fixture.bin"
    with fixture.open("xb") as f:
        f.write(blob)
    frames = o.simulate(rows,target)
    report.update(preflight=args.pin,workers=[])
    records = {}
    pids = set()
    for job in ORDER:
        if report["workers"]:
            time.sleep(5)
        folder = root/job
        folder.mkdir(mode=0o700)
        worker = dict(status="FAIL",preflight=args.pin)
        initial = rows.tobytes()
        resume = None
        if job=="suffix":
            initial = records["prefix"][1][-o.N*64:]
            resume = (root/"prefix/result/checkpoint.bin",o.hash_bytes(records["prefix"][1]))
        try:
            stats = attempt(folder,job,worker,proof,binary,fixture,resume,report)
            check(worker["pid"] not in pids,"Worker PID reused")
            pids.add(worker["pid"])
            worker["stats"] = stats
            summary,trace,checkpoint = compare_worker(folder,stats,job,frames,initial,proof)
            worker.update(summary)
            records[job] = (trace,checkpoint)
            if job=="prefix":
                check(trace==records["fullA"][0][:len(trace)],"Prefix not byte-exact")
            if job=="suffix":
                check((records["prefix"][0]+trace,checkpoint)==records["fullA"],"Cold recovery differs")
            if job=="fullB":
                check(records[job]==records["fullA"],"Fresh repeat differs")
            if job.startswith("full"):
                check(summary["losses"][-1]<summary["losses"][0],"Loss did not decline")
            worker["status"]="PASS"
            print(job,"PASS",stats["checkpoint"],flush=True)
        except Exception as exc:
            worker["error"]=str(exc)
            if not worker.get("executed") and (isinstance(exc,g.lease.AdmissionBusy) or
                                               str(exc).startswith("GPU admission did not obtain")):
                worker["status"]="INCOMPLETE"
                report["status"]="INCOMPLETE"
            raise
        finally:
            g.lease.atomic_json(folder/"worker.json",worker)
            report["workers"].append(dict(job=job,status=worker["status"],sha256=digest(folder/"worker.json")))
    check(proof["sources"]==source_inventory() and proof["binary"]==digest(binary) and
          proof["host"]["fixture"]==digest(fixture) and "mlx.core" not in sys.modules,"Changed source")
    report.update(exact_restart=True,exact_repeat=True,frames=30,train_image_reads=0,dev_reads=0,final_reads=0)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--cpu",action="store_true")
    mode.add_argument("--preflight",type=Path)
    cli.add_argument("--pin")
    cli.add_argument("--attest-m4",action="store_true")
    cli.add_argument("--out",type=Path,required=True)
    args=cli.parse_args()
    os.umask(0o077)
    args.out.mkdir(mode=0o700)
    root=args.out.resolve(strict=True)
    report=dict(schema=SCHEMA,status="FAIL",cpu=args.cpu)
    try:
        if args.cpu:
            check(not args.pin and not args.attest_m4,"Unexpected native flags")
            cpu(root,report)
        else:
            run(root,args,report)
        report["status"]="PASS"
    except Exception as exc:
        report["error"]=str(exc)
        raise
    finally:
        g.lease.atomic_json(root/"receipt.json",report)
