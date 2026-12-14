"""Guarded single-worker Room bounded tail measurements."""

from hashlib import sha256
import json
import os
from pathlib import Path
import sys
from time import sleep
from unittest.mock import patch

import phase140_gpu_lease as lease
import phase412_gpu_admission as guard
import run_phase417_fixed_filter_profile as baseline
from qualification_common import ROOT
sys.path.insert(0, str(ROOT))
import numpy as np
from mlx_gs import preview_checkpoint as preview
from mlx_gs.training.gradient_reference import project
from statistics import median, quantiles
from math import isfinite
from qualification_common import HERE, command, digest, invariants, inventory, metadata, write_report
from run_phase297_replay import check, resource

prior = baseline.prior
SOURCES = tuple(dict.fromkeys((*baseline.SOURCES, Path(__file__).name,
           "../../../../mlx_gs/training/gradient_reference.py", "../../../../mlx_gs/preview_checkpoint.py",
           "phase291_320/PHASE499_CONTRACT.md")))
ARMS = ("original", "wide")
SIZES = [(1024,576), (896,504), (768,432), (640,360), (512,288)]


def resized(original, size):
    # Uniform horizontal scaling and vertical center crop. Preserve pixel-center convention.
    w,h = size
    fx,fy,cx,cy = original["camera"]["intrinsics"]
    scale = w/384
    cam = dict(original["camera"], size=[w,h], intrinsics=[fx*scale, fy*scale,
               (cx+.5)*scale-.5, (cy+.5-128)*scale+h/2-.5])
    return dict(original, camera=cam)


def estimate(fields, camera):
    w,h = camera["size"]
    pose = np.asarray(camera["w2c"], dtype=np.float64)
    params = [fields[k].astype(np.float64) for k in preview.codec.FIELDS]
    xy, conic, _, _ = project(params, pose, camera["intrinsics"])
    radius = np.ceil(3*np.sqrt(np.linalg.eigvalsh(np.linalg.inv(conic))[:, -1])).clip(0,1000)
    valid = (params[0] @ pose[:3,:3].T + pose[:3,3])[:,2] > .01
    last = (np.asarray([w,h])+15)//16-1
    check(np.isfinite(xy).all() and np.isfinite(radius).all(), "Nonfinite projection")
    def count(pad):
        lo = np.floor((xy-(radius+pad)[:,None])/16).clip(0,last)
        hi = np.floor((xy+(radius+pad)[:,None])/16).clip(0,last)
        return int(np.prod(hi-lo+1, axis=1)[valid].sum())
    return dict(size=[w,h], nominal=count(0), padded=count(2))


def binding(arm):
    path = Path(os.environ["ROOM499_REPORT"]).resolve(strict=True)
    pin = os.environ["ROOM499_SHA"]
    check(digest(path) == pin, "Unreviewed workflow")
    rec = json.loads(path.read_bytes())
    m = rec["matrix"]
    check(rec["phase"] in ("498","475G") and rec["status"]=="PASS" and rec["reused"]==0 and
          rec["lock_events"][-1]["event"]=="owner_closed" and m["train_views"]==m["endpoint"]==255
          and m["exact_recovery"] and m["endpoint_fields"]==19, "Invalid workflow")
    ref,_,end,image = m["rows"]
    worker = rec["workers"][2]
    check(worker["result"]["result"]==end and
          ref["checkpoint_sha256"]==end["checkpoint_sha256"]==image["checkpoint_sha256"],"Model mismatch")
    root = path.with_name(path.stem+"_artifacts")/(worker["name"]+".private")
    desc,header,fields = preview.load_preview(root/"preview.json",end["preview_descriptor_sha256"],root/"model.splat")
    check(header["steps"]==255 and header["population"]==end["population"] and
          desc["camera"]["size"]==[384,256] and desc["camera"]["role"]=="train" and
          desc["camera"]["id"]=="train-0251" and desc["renderer"]==preview.KEYFIX_RENDERER and
          desc["checkpoint_sha256"]==end["checkpoint_sha256"],"Preview mismatch")
    qhd = resized(desc,(2560,1440))
    try:
        preview.validate_descriptor(qhd)
    except ValueError as e:
        check(str(e)=="Camera dimensions exceed the preview bounds", "Unexpected QHD failure")
    else:
        raise ValueError("Public dimension guard changed")
    q = estimate(fields,qhd["camera"])
    plans = [estimate(fields,resized(desc,size)["camera"]) for size in SIZES]
    base = estimate(fields,desc["camera"])
    check(base["nominal"]==end["preview_interactions"] and base["padded"]<1800000, "Control projection differs")
    selected = next(x for x in plans if 0<x["nominal"]<=x["padded"]<1800000)
    if arm=="wide":
        desc = resized(desc,selected["size"])
    preview.validate_descriptor(desc)
    return dict(kind="real", workload="room-tails", mode=arm, stage="499", block=0,
                seed=20402, density=str(header["population"]), gpu_ceiling=15, workflow=pin,
                qhd=q, public_rejected=True, plans=plans, original=base,
                selected=selected if arm=="wide" else base, anchor=end["preview_frame_sha256"]), (desc,fields)


def measure(mx,job,inputs):
    descriptor, params = inputs
    hosts, rows = [], []
    for i in range(260):
        if i%32==0:
            hosts.append(guard.host_guard())
        frame, info = preview.render_frame(descriptor,params)
        signature = sha256(frame.tobytes()).hexdigest()
        check(info["device"]=="Apple M4" and info["interactions"]==job["selected"]["nominal"]
              and 0<info["interactions"]<=2000000 and isfinite(info["seconds"]) and info["seconds"]>0
              and (not rows or signature==rows[0]["frame"]) and
              (job["mode"]!="original" or signature==job["anchor"]), "Render differed")
        rows.append(dict(info,frame=signature,warmup=i<4))
    hosts.append(guard.host_guard())
    values=[1000*r["seconds"] for r in rows[4:]]
    q=quantiles(values,n=100,method="inclusive")
    return dict(rows=rows,hosts=hosts,median_ms=median(values),p95_ms=q[94],p99_ms=q[98],max_ms=max(values))


def summarize(rows,matrix):
    row, = prior.indexed(rows,matrix).values()
    result = row["result"]
    check(len(result["rows"])==260 and len(result["hosts"])==10,"Incomplete renderer")
    return result


def worker(args):
    fd = lease.require_inherited_lease()
    job = json.loads(args.worker)
    try:
        expected, original = binding(job["mode"])
        check(job == expected, "Unexpected render job")
        wheels = json.loads((args.out.parent / "wheel_cache_manifest.json").read_bytes())
        check(wheels == json.loads((HERE / prior.WHEELS).read_bytes()) and not wheels["missing"],
              "Profile dependencies differ")
        guard.host_guard()
        import mlx.core as mx

        mx.set_cache_limit(6 * 2**30)
        before = resource(mx)
        with mx.stream(mx.gpu):
            result = measure(mx, job, original)
        result["worker_resources"] = [before, resource(mx)]
        check(lease.require_inherited_lease() == fd, "Render worker lost the lease")
    finally:
        sleep(4)
    checksum = sha256(json.dumps(result, sort_keys=True, allow_nan=False).encode()).hexdigest()
    write_report(args.out, dict(status="PASS", job=job, invariants=invariants(), runtime=metadata(),
                               dependency_inventory_sha=prior.hash_inventory(inventory()), result=result,
                               output_checksums={"result": checksum}))
    return 0


def bounded_child(argv, log, fd, env, cwd):
    import shlex
    import subprocess

    argv = list(map(str, argv))
    child_env = dict(env, SPLAT_LEASE_FD=str(fd), SPLAT_LEASE_PID=str(os.getpid()))
    with log.open("x") as out:
        print("COMMAND:", shlex.join(argv), file=out, flush=True)
        return subprocess.run(argv, cwd=cwd, env=child_env, pass_fds=(fd,), timeout=240,
                              stdout=out, stderr=subprocess.STDOUT).returncode


def main():
    cli = prior.parser()
    cli.add_argument("--cpu-preflight", action="store_true")
    cli.add_argument("--arm", choices=ARMS)
    args = cli.parse_args()
    check(not os.path.lexists(args.out), "Require a fresh report path")
    if args.worker:
        return worker(args)
    check(args.arm in ARMS and args.resume_from is None and args.stop_after is None,
          "Require a fresh single-arm job")
    matrix = [binding(args.arm)[0]]
    proof = dict(status="PASS", phase="499", jobs=matrix, image_reads=0,
                 source_sha256={name: digest(HERE / name) for name in SOURCES})
    check("mlx.core" not in sys.modules, "CPU preflight imported MLX")
    if args.cpu_preflight:
        write_report(args.out, proof)
        return 0
    cpu = Path(os.environ["PHASE499_PREFLIGHT"]).resolve(strict=True)
    check(digest(cpu) == os.environ["PHASE499_PREFLIGHT_SHA"] and json.loads(cpu.read_bytes()) == proof,
          "Fresh arm differs from reviewed preflight")
    rc, host, _ = command(["sysctl", "-n", "machdep.cpu.brand_string"], timeout=10)
    check(args.attest_m4 and rc == 0 and host.strip() == "Apple M4", "Verified Apple M4 host required")
    with (patch.object(prior.training_lease.harness, "run_child", bounded_child),
          patch.object(lease, "LEGACY", guard.LEGACY), patch.object(lease, "legacy_pids", guard.campaign_legacy_pids),
          patch.object(prior.admission, "CEILING", prior.GPU_CEILING),
          patch.object(prior.training_lease, "stable_gate", guard.admission)):
        return prior.campaign(args, "499", Path(__file__).name, lambda stage: matrix,
                              lambda rows, stage: summarize(rows, matrix), SOURCES)


if __name__ == "__main__":
    raise SystemExit(main())
