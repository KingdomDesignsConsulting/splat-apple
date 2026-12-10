"""Admit two installed v2 CLI processes, each checked against a frozen native result."""
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import resource
import subprocess
import sys
from time import perf_counter, sleep
from unittest.mock import patch

import audit_phase344_installed_workflow as cpu
import build_phase344_streamed_wheel as package
import phase191_training_lease as training_lease
import run_phase181_matched_capacity as admission
from phase138_checkpoint import hash_inventory
from phase140_gpu_lease import require_inherited_lease
from phase147_evidence import indexed
from qualification_common import ROOT, digest, invariants, inventory, metadata, write_report
from run_phase140_143 import label
from run_phase164_dense import parser
from run_phase231_foundation import campaign
from run_phase261_integrated import SOURCES
from run_phase297_replay import check
from run_phase334_kitchen_final import DOC, GPU_CEILING, shared_admission

STAGE="344"
CPU="fb0956e47bd137f50a94231ca3acf2cac8c612483d5ec84fd795de2ca56f70c9"
PROFILE="e46b992c871f619ed0da33b40479008727ba40e2f58df3a37aa6f4ef9e712835"
WHEEL="ca25d175dea82271dc15463ed3a71bcba5a4b6c9072bd9f41fd950c08161b18c"
DECODED="025249d4218e701fa3509772faaaac436e21a71f48fff340939618836056a21d"
CONTRACT="phase291_320/PHASE344_INSTALLED_V2_CONTRACT.md"


def jobs(stage):
    receipt=DOC/"phase344_installed_cpu_receipt.json"
    check(stage==STAGE and digest(receipt)==CPU and digest(package.PROFILE)==PROFILE,"CPU qualification changed")
    data=cpu.read(receipt)
    check(data["wheel_sha256"]==WHEEL and data["status"]=="PASS" and data["probe_sha256"]==digest(cpu.PROBE),
          "Wheel or origin observer differs from CPU qualification")
    return [dict(stage=stage,kind="real",workload="installed-v2",density=size,block=i,mode=role,
                 seed=20402,gpu_ceiling=GPU_CEILING,wheel_sha256=WHEEL,source_profile_sha256=PROFILE)
            for i,(size,role) in enumerate((("4096x640x480","resumed"),("2x32x16","spill-preview")))]


def launch(directory,name,fd,module,argv,required):
    work=Path(os.environ["PHASE344_WORK"]).resolve(strict=True)
    cwd=work/"consumer"
    site=work/"venv/lib"/f"python{sys.version_info.major}.{sys.version_info.minor}"/"site-packages"
    check(not work.is_relative_to(ROOT.parents[1]) and not list(cwd.iterdir()) and
          all(digest(site/"mlx_gs"/k)==v for k,v in package.source_inventory().items()) and
          digest(site/"splat344_origin_observer.py")==digest(cpu.PROBE) and
          (site/"splat344_origin_observer.pth").read_text()=="import splat344_origin_observer\n",
          "Installed source or observer changed before dispatch")
    origin=directory/(name+".origin.json")
    env=cpu.origin_env(origin)
    env.update(SPLAT_LEASE_FD=str(fd),SPLAT_LEASE_PID=str(os.getpid()))
    check(resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss==0,"Wrapper launched a prior subprocess")
    start=perf_counter()
    stdout=directory/(name+".stdout.json")
    stderr=directory/(name+".stderr.log")
    with stdout.open("xb") as log, stderr.open("xb") as err:
        with subprocess.Popen([work/"venv/bin/python","-I","-m",module,*map(str,argv)],cwd=cwd,env=env,
                              stdout=log,stderr=err,pass_fds=(fd,)) as process:
            try:
                code=process.wait(timeout=240)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
                raise
    wall=perf_counter()-start
    rss=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    check(code==0 and rss>0 and require_inherited_lease()==fd and not list(cwd.iterdir()),"Installed CLI failed")
    provenance=cpu.verify_origin(origin,module,required)
    return dict(wall_seconds=wall,rss_bytes=rss,cli_pid=process.pid,worker_pid=os.getpid(),lease_inherited=True,
                returncode=code,origin=provenance,origin_sha256=digest(origin),stdout_sha256=digest(stdout),
                stderr_sha256=digest(stderr)),cpu.read(stdout)


def resumed(directory,name,fd,out):
    s=package.profile()["streamed"]
    history=ROOT/s["previous_dir"]
    descriptor=cpu.STREAM/"descriptor.json"
    storage=cpu.STREAM/"prepared"
    before=history/s["before_path"]/"model.splat"
    original=history/s["reference_path"]
    archived=history/s["resume_receipt_path"]/"receipt.json"
    check(digest(DOC/"phase342_streamed_benchmark_readback.json")==s["phase342_readback_sha256"] and
          digest(descriptor)==s["descriptor_sha256"] and digest(storage/"manifest.json")==s["prepared_sha256"] and
          digest(before)==s["resume_sha256"] and digest(original/"model.splat")==s["endpoint_sha256"] and
          digest(archived)==s["expected_receipt_sha256"] and digest(original/"receipt.json")==s["reference_receipt_sha256"],
          "Streamed native reference changed")
    argv=["--descriptor",descriptor,"--descriptor-sha256",s["descriptor_sha256"],"--prepared",storage,"--steps","2",
          "--preview-camera","train-0090","--resume",before,"--resume-sha256",s["resume_sha256"],"--out",out]
    run,data=launch(directory,name,fd,"mlx_gs.prepared_train_streamed",argv,
                    ["prepared_train_streamed.py","prepared_train.py","training/deterministic_shape.py"])
    expected=cpu.read(archived)
    for key in ("training_seconds",):
        check(math.isfinite(data[key]) and 0<data[key]<=run["wall_seconds"],"Invalid training timing")
    check(set(data)==set(expected) and all(data[k]==expected[k] for k in expected if k!="training_seconds") and
          data==cpu.read(out/"receipt.json") and digest(out/"model.splat")==data["checkpoint_sha256"]==s["endpoint_sha256"] and
          digest(out/"preview.json")==data["preview_descriptor_sha256"] and
          (out/"model.splat").read_bytes()==(original/"model.splat").read_bytes(),"Installed streaming differs")
    return dict(**run,result=data,receipt_sha256=digest(out/"receipt.json"),exact_checkpoint_bytes=True)


def spill(directory,name,fd,out):
    from PIL import Image
    s=package.profile()["corrected_preview"]
    prior=DOC/"phase340_corrected_preview_readback.json"
    descriptor,model=cpu.SPILL/"spill-v2.json",cpu.SPILL/"spill.splat"
    check(digest(prior)==s["phase340_readback_sha256"] and digest(descriptor)==s["descriptor_sha256"] and
          digest(model)==s["checkpoint_sha256"],"Corrected reference changed")
    argv=["--descriptor",descriptor,"--descriptor-sha256",s["descriptor_sha256"],"--checkpoint",model,"--out",out]
    run,data=launch(directory,name,fd,"mlx_gs.preview_checkpoint",argv,["preview_checkpoint.py","training/bounded_tiles_keyfix.py"])
    png=out/"preview.png"
    expected=cpu.read(prior)
    with Image.open(png) as image:
        check(image.mode=="RGB" and image.size==(32,16),"Unexpected spill output format")
        decoded=sha256(image.tobytes()).hexdigest()
    check(data==cpu.read(out/"receipt.json") and data["status"]=="PASS" and data["renderer"]=="bounded-sh0-keyfix-v2" and
          data["render"]["device"]=="Apple M4" and data["render"]["interactions"]==expected["corrected_interactions"] and
          data["frame_sha256"]==expected["corrected_frame_sha256"] and data["checkpoint_sha256"]==s["checkpoint_sha256"] and
          data["descriptor_sha256"]==s["descriptor_sha256"] and data["png_sha256"]==digest(png)==expected["corrected_png_sha256"] and
          decoded==DECODED,"Installed corrected preview differs")
    return dict(**run,result=data,receipt_sha256=digest(out/"receipt.json"),decoded_sha256=decoded)


def worker(args):
    fd=require_inherited_lease()
    job=json.loads(args.worker)
    check(job in jobs(STAGE) and cpu.read(args.out.parent/"wheel_cache_manifest.json")==cpu.read(DOC/"wheels.json"),
          "Worker specification or supervisor wheels differ")
    name=label(job)
    out=args.out.parent/(name+".private")
    try:
        cell=resumed if job["mode"]=="resumed" else spill
        result=cell(args.out.parent,name,fd,out)
    finally:
        sleep(4)
    write_report(args.out,dict(status="PASS",job=job,invariants=invariants(),runtime=metadata(),
                               dependency_inventory_sha=hash_inventory(inventory()),result=result,
                               output_checksums={k:result[k] for k in ("receipt_sha256","stdout_sha256","stderr_sha256","origin_sha256")}))
    return 0


def summarize(rows,stage):
    results={row["job"]["mode"]:row["result"] for row in indexed(rows,jobs(stage)).values()}
    check(len({r[k] for r in results.values() for k in ("cli_pid","worker_pid")})==4,"Worker or child process reused")
    return dict(rows=results,installed_wheel_sha256=WHEEL,exact_source_profile_sha256=PROFILE,
                exact_native_streamed_resume=True,exact_corrected_spill_preview=True)


def main():
    sys.path.insert(0,str(ROOT))
    cli=parser()
    cli.add_argument("--wheel",type=Path)
    args=cli.parse_args()
    if args.worker:
        return worker(args)
    check(args.wheel and digest(args.wheel)==WHEEL and args.attest_m4 and args.resume_from is None and args.stop_after is None,
          "Require frozen wheel and complete fresh M4 campaign")
    with cpu.installed(args.wheel.resolve(strict=True)) as (work,installed):
        cpu.exercise_observer(work)
        check(installed["distributions"]==cpu.read(DOC/"phase344_installed_cpu_receipt.json")["isolated_inventory"],
              "Installed dependencies differ")
        with (patch.dict(os.environ,{"PHASE344_WORK":str(work)}),patch.object(admission,"CEILING",GPU_CEILING),
              patch.object(training_lease,"stable_gate",shared_admission)):
            return campaign(args,STAGE,Path(__file__).name,jobs,summarize,(
                *SOURCES,CONTRACT,"phase291_320/phase344_installed_cpu_receipt.json","phase291_320/phase344_source_profile.json",
                "phase291_320/phase344_origin_probe.py","phase291_320/phase342_streamed_benchmark_readback.json",
                "phase291_320/phase340_corrected_preview_readback.json","phase291_320/wheels.json",
                "build_phase344_streamed_wheel.py","audit_phase344_installed_workflow.py","audit_phase339_installed_workflow.py",
                "build_phase339_prepared_wheel.py","run_phase229_training_install.py","run_phase334_kitchen_final.py",
                "run_phase297_replay.py","run_phase181_matched_capacity.py"))


if __name__=="__main__":
    sys.exit(main())
