"""Build a deterministic private training wheel and test it from a fresh install."""
import base64
import csv
import hashlib
from io import StringIO
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from phase138_checkpoint import hash_inventory
from phase140_gpu_lease import require_inherited_lease
from phase147_evidence import indexed
from phase191_training_lease import run_campaign
from qualification_common import ROOT, command, digest, invariants, inventory, metadata, write_report
from run_phase164_dense import parser


FILES = (
    "__init__.py", "core/__init__.py", "core/gaussians.py",
    "renderer/__init__.py", "renderer/projected_metal.py", "renderer/projection.py",
    "renderer/rasterizer.py", "renderer/renderer.py", "training/__init__.py",
    "training/adaptive_session.py", "training/bounded_tiles.py", "training/differentiable.py",
    "training/losses.py", "training/separable_loss.py", "training/trainer.py",
    "training/training_session.py",
)
PACKAGE = "splat_apple_adaptive_training-0.1.0.dev229"
METADATA = (
    "Metadata-Version: 2.1\nName: splat-apple-adaptive-training\nVersion: 0.1.0.dev229\n"
    "Summary: Private Apple Silicon Splat-Apple training experiment\nRequires-Python: >=3.13,<3.14\n"
    "Requires-Dist: mlx == 0.32.4\nRequires-Dist: mlx-metal == 0.32.4\n"
    "Requires-Dist: numpy == 2.4.2\n"
)


def build(directory):
    tag = "py3-none-macosx_14_0_arm64"
    path = directory/f"{PACKAGE}-{tag}.whl"
    info = PACKAGE+".dist-info/"
    payload = {"mlx_gs/"+name: (ROOT/"mlx_gs"/name).read_bytes() for name in FILES}
    payload[info+"METADATA"]=METADATA.encode()
    payload[info+"WHEEL"]=(f"Wheel-Version: 1.0\nRoot-Is-Purelib: true\nTag: {tag}\n").encode()
    manifest=StringIO()
    record=csv.writer(manifest,lineterminator="\n")
    for name,data in payload.items():
        sha=base64.urlsafe_b64encode(hashlib.sha256(data).digest()).decode().rstrip("=")
        record.writerow((name,"sha256="+sha,len(data)))
    record.writerow((info+"RECORD","",""))
    payload[info+"RECORD"]=manifest.getvalue().encode()
    with ZipFile(path,"x") as archive:
        for name,data in payload.items():
            archive.writestr(ZipInfo(name),data,compress_type=ZIP_DEFLATED)
    return path


def checked(arguments,directory):
    rc,out,err=command(arguments,cwd=directory)
    if rc:
        raise RuntimeError(f"Installation check failed ({rc}): {out}\n{err}")
    return out


def jobs(_):
    return [dict(kind="install",workload="adaptive",density="exact",mode="wheel",
                 block=0,seed=22901,gpu_ceiling=35)]


SMOKE = """
from pathlib import Path
import json,sys
import mlx.core as mx
import numpy as np
from mlx_gs.training.adaptive_session import AdaptiveSession
from mlx_gs.training.differentiable import loss_for, render
from mlx_gs.training.bounded_tiles import render as bounded
from mlx_gs.training.separable_loss import loss_for as separable
from mlx_gs.training.trainer import Camera
import mlx_gs.training.adaptive_session as installed
assert Path(installed.__file__).is_relative_to(Path(sys.prefix))
mx.set_cache_limit(6*2**30)
params=dict(means=mx.array([[.1,.02,2.],[-.12,.1,2.3]]),scales=mx.full((2,3),-2.5),
            quaternions=mx.array([[1.,0,0,0],[1.,0,0,0]]),opacities=mx.zeros((2,1)),
            sh_coeffs=mx.zeros((2,1,3)))
camera=Camera(31,29,27.,26.,15.5,14.5,mx.eye(4))
target=mx.full((29,31,3),.16)
image=render(params,camera)
np.testing.assert_array_equal(np.asarray(image),np.asarray(bounded(params,camera)))
_,expected=mx.value_and_grad(lambda p:loss_for(render(p,camera),target))(params)
session=AdaptiveSession(params,"phase229-installed")
loss,_,actual=session.step(target,camera)
errors={}
for key in params:
    a,b=np.asarray(expected[key]),np.asarray(actual[key])
    np.testing.assert_allclose(a,b,atol=3e-5,rtol=2e-3)
    errors[key]=float(np.max(np.abs(a-b)))
path=Path("installed_test.npz")
session.save(path)
restored=AdaptiveSession.load(path,"phase229-installed")
assert restored.steps==1
for key in params:
    np.testing.assert_array_equal(np.asarray(session.params[key]),np.asarray(restored.params[key]))
    for moment in ("m","v"):
        np.testing.assert_array_equal(np.asarray(session.optimizers[key].state[key][moment]),
                                      np.asarray(restored.optimizers[key].state[key][moment]))
assert not any(name.startswith(("torch_gs","mlx3d","mlx_gs.renderer.mlx3d_cpp_compat")) for name in sys.modules)
assert mx.get_peak_memory()<13*2**30
print(json.dumps(dict(loss=float(loss.item()),peak_bytes=mx.get_peak_memory(),gradient_max_abs=errors,
                      shape=list(image.shape), rgb_exact=True, checkpoint_exact=True, forward_backend_isolated=True)))
"""


def worker(args):
    require_inherited_lease()
    job=json.loads(args.worker)
    if job not in jobs("229"):
        raise ValueError("Unexpected wheel worker")
    dependency_sha=hash_inventory(inventory())
    with TemporaryDirectory(prefix="splat-phase229-") as temporary:
        directory=Path(temporary)
        wheel=build(directory)
        wheel_sha=digest(wheel)
        installed=Path(sys.executable).parent.parent/"lib"/f"python{sys.version_info.major}.{sys.version_info.minor}"/"site-packages"
        checked([sys.executable,"-m","pip","--isolated","install","--no-index","--no-deps",wheel],directory)
        checked([sys.executable,"-m","pip","check"],directory)
        missing=("import sys; sys.path.insert(0,sys.argv[1]); "
                 "import mlx_gs.training.adaptive_session")
        # Resolve only the staged package in a dependency-free Python process.
        with ZipFile(wheel) as archive:
            archive.extractall(directory/"source")
        rc,out,err=command([sys.executable,"-I","-S","-c",missing,directory/"source"],cwd=directory)
        if rc==0 or "No module named 'mlx'" not in err:
            raise AssertionError("Unexpected missing-dependency behavior")
        result=json.loads(checked([sys.executable,"-I","-c",SMOKE],directory))
        result.update(wheel_sha=wheel_sha,wheel_name=wheel.name,missing_mlx="ModuleNotFoundError",
                      module_source_sha={name:digest(installed/"mlx_gs"/name) for name in FILES})
        if result["module_source_sha"]!={name:digest(ROOT/"mlx_gs"/name) for name in FILES}:
            raise AssertionError("Installed source differs")
    write_report(args.out,dict(status="PASS",job=job,invariants=invariants(),runtime=metadata(),
        dependency_inventory_sha=dependency_sha,result=result,
        output_checksums={"training_wheel":wheel_sha}))
    return 0


def summarize(rows,phase):
    return [row["result"] for row in indexed(rows,jobs(phase)).values()]


if __name__=="__main__":
    p=parser()
    p.add_argument("--build-local",action="store_true")
    args=p.parse_args()
    if args.build_local:
        print(build(args.out.resolve()))
    else:
        sources=("phase191_training_lease.py",*("../../../../mlx_gs/"+name for name in FILES))
        sys.exit(worker(args) if args.worker else run_campaign(args,"229",Path(__file__).name,jobs,summarize,sources))
