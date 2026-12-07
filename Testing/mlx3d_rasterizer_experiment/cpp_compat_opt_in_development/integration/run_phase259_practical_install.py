"""Build and smoke-test the private, opt-in practical training wheel."""
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile
from unittest.mock import patch

from phase138_checkpoint import hash_inventory
from phase140_gpu_lease import AdmissionBusy, require_inherited_lease
from phase147_evidence import indexed
from qualification_common import HERE,ROOT,command,digest,invariants,inventory,memory_pressure_gate,metadata,write_report
from run_phase164_dense import parser
from run_phase181_matched_capacity import stable_gate
from run_phase231_foundation import campaign
import run_phase229_training_install as prior
import run_phase140_143 as harness


FILES=prior.FILES+("training/practical_session.py","training/practical_checkpoint.py")
PACKAGE="splat_apple_practical_training-0.2.0.dev259"
METADATA=prior.METADATA.replace("adaptive-training","practical-training").replace("0.1.0.dev229","0.2.0.dev259")


def build(directory):
    with patch.multiple(prior,FILES=FILES,PACKAGE=PACKAGE,METADATA=METADATA):
        return prior.build(directory)


def jobs(_):
    return [dict(kind="installed",workload="practical",density="contract",mode="wheel",block=0,seed=25901,gpu_ceiling=35)]


SMOKE="""
from pathlib import Path
import sys,json
sys.path.insert(0,sys.argv[1])
from phase140_gpu_lease import require_inherited_lease
require_inherited_lease()
import mlx.core as mx
import numpy as np
from mlx_gs.training import practical_session
assert Path(practical_session.__file__).is_relative_to(Path(sys.prefix))
from run_phase256_practical import jobs,transactional
mx.set_cache_limit(6*2**30)
data=transactional(mx,np,jobs("256")[0])
assert not any(name.startswith(("torch_gs","mlx3d","mlx_gs.renderer.mlx3d_cpp_compat")) for name in sys.modules)
print(json.dumps(data))
"""


def worker(args):
    fd=require_inherited_lease()
    job=json.loads(args.worker)
    if job not in jobs("259"):
        raise ValueError("Unexpected installed qualification")
    dependency_sha=hash_inventory(inventory())
    with TemporaryDirectory(prefix="splat-phase259-") as d:
        root=Path(d)
        wheel=build(root)
        wheel_sha=digest(wheel)
        prior.checked([sys.executable,"-m","pip","--isolated","install","--no-index","--no-deps",wheel],root)
        prior.checked([sys.executable,"-m","pip","check"],root)
        admission={"gpu_gate_attempts":[]}
        try:
            gate=stable_gate(admission,settle_seconds=0)
            free=memory_pressure_gate()
        except RuntimeError as exc:
            print(f"Deferred installed GPU smoke: {exc}",flush=True)
            return 75
        argv=[sys.executable,"-I","-c",SMOKE,str(HERE)]
        print("+ "+shlex.join(argv),flush=True)
        env={**os.environ,"SPLAT_LEASE_PID":str(os.getpid())}
        child=subprocess.run(argv,cwd=root,env=env,pass_fds=(fd,),capture_output=True,text=True,timeout=180)
        if child.returncode:
            raise ValueError(f"Installed worker failed: {child.stderr}")
        result=json.loads(child.stdout)
        result["installed_worker_gate"]=dict(confirmations=gate["confirmations"],attempts=admission["gpu_gate_attempts"],
                                             free_memory_pct=free)
        with ZipFile(wheel) as archive:
            archive.extractall(root/"package")
        missing="import sys;sys.path.insert(0,sys.argv[1]);import mlx_gs.training.practical_session"
        rc,_,err=command([sys.executable,"-I","-S","-c",missing,root/"package"],cwd=root)
        if not rc or "No module named 'mlx'" not in err:
            raise ValueError("Unexpected missing-runtime behavior")
        installed=Path(sys.executable).parent.parent/"lib"/f"python{sys.version_info.major}.{sys.version_info.minor}"/"site-packages"
        file_sha={name:digest(installed/"mlx_gs"/name) for name in FILES}
        if file_sha!={name:digest(ROOT/"mlx_gs"/name) for name in FILES}:
            raise ValueError("Installed module identity differs")
        result.update(wheel_sha=wheel_sha,wheel_name=wheel.name,installed_source=file_sha,
                      forward_isolation=True,missing_mlx="ModuleNotFoundError")
    write_report(args.out,dict(status="PASS",job=job,invariants=invariants(),runtime=metadata(),
        dependency_inventory_sha=dependency_sha,result=result,output_checksums=dict(wheel=wheel_sha)))
    return 0


def summarize(rows,phase):
    return [row["result"] for row in indexed(rows,jobs(phase)).values()]


def installed_campaign(args,sources):
    launch=harness.run_child
    def deferred_is_incomplete(*args,**kwargs):
        result=launch(*args,**kwargs)
        if result==75:
            raise AdmissionBusy("Fresh installed-worker GPU or memory admission deferred")
        return result
    with patch.object(harness,"run_child",deferred_is_incomplete):
        return campaign(args,"259",Path(__file__).name,jobs,summarize,sources)


if __name__=="__main__":
    p=parser()
    p.add_argument("--build-local",action="store_true")
    args=p.parse_args()
    if args.build_local:
        print(build(args.out.resolve()))
    else:
        sources=("run_phase229_training_install.py","run_phase231_foundation.py","run_phase256_practical.py",
                 *("../../../../mlx_gs/"+name for name in FILES))
        sys.exit(worker(args) if args.worker else installed_campaign(args,sources))
