"""Four serialized M4 processes using only the installed frozen prepared-workflow wheel."""
from contextlib import contextmanager
import json
import math
import os
from pathlib import Path
import resource
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter, sleep
from unittest.mock import patch

from audit_phase339_installed_workflow import DIST, INSPECT, PINS, PREPARED, REQUIREMENTS, inspect_payload, run
from build_phase339_prepared_wheel import source_inventory
from phase138_checkpoint import hash_inventory
from phase140_gpu_lease import require_inherited_lease
import phase191_training_lease as training_lease
from qualification_common import HERE, ROOT, cached_wheelhouse, clean_env, digest, invariants, inventory, metadata, write_report
from run_phase164_dense import parser
import run_phase181_matched_capacity as admission
from run_phase231_foundation import campaign
from run_phase261_integrated import SOURCES
from run_phase297_replay import check
from run_phase334_kitchen_final import DOC, GPU_CEILING, shared_admission
import run_phase337_prepared_process_restart as reference

STAGE = "339"
WHEEL = "3933d3de7284be9b17c25fd1c1186b82ee5ab3e13872d2821f0f4531ebfab88e"
CPU = "5ea700001eb767767f80b2ffd6574f420d1e2f5ed284156f8459f40e2acb5a92"
P337 = "0c655ea4820ceae7e6b8ed13efb18efd1a17841bef436e522b74df35d87773e7"
CONTRACT = "phase291_320/PHASE339_INSTALLED_M4_CONTRACT.md"


def read(path):
    return json.loads(path.read_text())


def cpu_record():
    path = DOC / "phase339_installed_cpu_receipt.json"
    check(digest(path)==CPU, "CPU installation qualification differs")
    return read(path)


def prepared():
    folder = Path(os.environ.get("PHASE339_PREPARED",PREPARED)).resolve(strict=True)
    descriptor, bundle = folder/"descriptor.json",folder/"prepared.npz"
    check(digest(descriptor)==PINS["descriptor.json"] and digest(bundle)==PINS["prepared.npz"],
          "Phase 336 authenticated input differs")
    return descriptor, bundle, dict(descriptor_sha256=PINS["descriptor.json"],prepared_sha256=PINS["prepared.npz"])


def jobs(stage):
    check(stage==STAGE and digest(DOC/"phase337_prepared_process_restart_readback.json")==P337,
          "Historical restart qualification differs")
    record=cpu_record()
    check(record["status"]=="PASS" and record["wheel_sha256"]==WHEEL, "Unqualified wheel")
    _,_,inputs=prepared()
    return [dict(stage=stage, kind="real",workload="installed-restart",density="4096x256x192",
                 block=i,mode=mode,seed=20402,gpu_ceiling=GPU_CEILING,wheel_sha256=WHEEL,
                 source_phase337_sha256=P337,**inputs) for i,mode in enumerate(reference.MODES)]


@contextmanager
def installed_environment(wheel):
    """Authenticate and install before admission. No MLX device import during setup."""
    check(digest(wheel)==WHEEL, "Selected wheel digest differs")
    inspect_payload(wheel,cpu_record()["source_inventory"])
    with TemporaryDirectory(prefix="splat339-admitted-install-") as folder:
        work=Path(folder)
        py=work/"venv/bin/python"
        cwd=work/"consumer"
        cwd.mkdir()
        env={k:v for k,v in clean_env().items() if not k.startswith(("PYTHON","DYLD_","PIP_"))}
        deps=cached_wheelhouse(REQUIREMENTS,work/"wheels",work/"local_wheels.json")
        check({k:v["sha256"] for k,v in deps.items()}==cpu_record()["dependencies"], "CPU-qualified dependencies differ")
        run([sys.executable,"-I","-m","venv",work/"venv"],cwd,env)
        run([py,"-I","-c","from importlib.util import find_spec; assert find_spec('mlx_gs') is None"],cwd,env)
        run([py,"-I","-m","pip","--isolated","--disable-pip-version-check","install","--no-index","--no-cache-dir",
             "--only-binary=:all:","--find-links",work/"wheels",wheel],cwd,env)
        run([py,"-I","-m","pip","--isolated","check"],cwd,env)
        installed=json.loads(run([py,"-I","-c",INSPECT,DIST],cwd,env).stdout)
        check(installed["files"]==source_inventory() and installed["distributions"]==cpu_record()["isolated_inventory"],
              "Private CLI installed source or environment differs")
        with patch.dict(os.environ,{"PHASE339_INSTALLED_PREFIX":str(work)}):
            yield


def installed_child(directory,name,lease_fd,module,args):
    work=Path(os.environ["PHASE339_INSTALLED_PREFIX"]).resolve(strict=True)
    py=work/"venv/bin/python"
    cwd=work/"consumer"
    check(not cwd.is_relative_to(ROOT) and not list(cwd.iterdir()) and not work.is_relative_to(ROOT),
          "Child must run in an unrelated empty cwd")
    site=work/"venv/lib"/f"python{sys.version_info.major}.{sys.version_info.minor}"/"site-packages"/"mlx_gs"
    check(all(digest(site/f)==h for f,h in cpu_record()["source_inventory"].items()),"Installed payload changed")
    env={k:v for k,v in clean_env().items() if not k.startswith(("PYTHON","DYLD_","PIP_"))}
    env.update(SPLAT_LEASE_FD=str(lease_fd),SPLAT_LEASE_PID=str(os.getpid()))
    check(resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss==0,"Wrapper previously launched a child")
    start=perf_counter()
    with (directory/f"{name}.stdout.json").open("xb") as stdout, (directory/f"{name}.stderr.log").open("xb") as stderr:
        with subprocess.Popen([py,"-I","-m",module,*args],cwd=cwd,env=env,
                              stdout=stdout,stderr=stderr,pass_fds=(lease_fd,)) as process:
            try:
                code=process.wait(timeout=240)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
                raise
    wall=perf_counter()-start
    usage=resource.getrusage(resource.RUSAGE_CHILDREN)
    check(require_inherited_lease()==lease_fd and code==0 and usage.ru_maxrss>0 and math.isfinite(wall) and wall>0 and
          not list(cwd.iterdir()),"Installed CLI failed or violated process isolation")
    return dict(module=module,wall_seconds=wall,rss_bytes=usage.ru_maxrss,worker_pid=os.getpid(),
                cli_pid=process.pid,lease_inherited=True,returncode=code,
                wheel_sha256=WHEEL,isolated_cli=True,outside_checkout=True,package_files_verified=21,
                stdout_sha256=digest(directory/f"{name}.stdout.json"),stderr_sha256=digest(directory/f"{name}.stderr.log"))


def worker(args):
    fd=require_inherited_lease()
    job=json.loads(args.worker)
    check(job in jobs(STAGE),"Unexpected installed worker")
    directory=args.out.parent
    check(read(directory/"wheel_cache_manifest.json")==read(DOC/"wheels.json"),"Supervisor dependencies differ")
    with patch.multiple(reference,STAGE=STAGE,jobs=jobs,child=installed_child):
        try:
            result=(reference.preview_cell(directory,job,fd) if job["mode"]=="preview" else
                    reference.train_cell(directory,job,fd,prepared()))
        finally:
            sleep(4)
    write_report(args.out,dict(status="PASS",job=job,invariants=invariants(),runtime=metadata(),
                               dependency_inventory_sha=hash_inventory(inventory()),result=result,
                               output_checksums={k:result[k] for k in ("receipt_sha256","stdout_sha256","stderr_sha256")}))
    return 0


def summarize(rows,stage):
    with patch.object(reference,"jobs",jobs):
        summary=reference.summarize(rows,stage)
    check(all(r["wheel_sha256"]==WHEEL and r["isolated_cli"] and r["outside_checkout"] and
              r["package_files_verified"]==21 for r in summary["rows"].values()),"Unqualified installed subprocess")
    return summary


def main():
    sys.path.insert(0,str(ROOT))
    cli=parser()
    cli.add_argument("--wheel",type=Path)
    args=cli.parse_args()
    if args.worker:
        return worker(args)
    check(args.wheel and args.attest_m4 and args.resume_from is None and args.stop_after is None,
          "Require an authenticated wheel and complete fresh M4 campaign")
    with (installed_environment(args.wheel.resolve(strict=True)),patch.object(admission,"CEILING",GPU_CEILING),
          patch.object(training_lease,"stable_gate",shared_admission)):
        return campaign(args,STAGE,Path(__file__).name,jobs,summarize,(
            *SOURCES,CONTRACT,"phase291_320/phase339_installed_cpu_receipt.json",
            "phase291_320/phase337_prepared_process_restart_readback.json","phase291_320/phase336_prepared_training_readback.json",
            "phase291_320/wheels.json","run_phase337_prepared_process_restart.py","run_phase336_prepared_training.py",
            "run_phase334_kitchen_final.py","run_phase297_replay.py","run_phase181_matched_capacity.py",
            "build_phase339_prepared_wheel.py","audit_phase339_installed_workflow.py",
        ))


if __name__=="__main__":
    sys.exit(main())
