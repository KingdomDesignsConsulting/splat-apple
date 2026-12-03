"""Build and independently exercise an experimental forward-renderer wheel."""
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import zipfile

from phase138_checkpoint import hash_inventory
from phase140_gpu_lease import require_inherited_lease
from phase147_evidence import indexed
from qualification_common import (ROOT,HERE,FAST,EXPECTED_WHEEL,cached_wheelhouse,command,digest,invariants,
                                  inventory,isolated_runtime,metadata,output_paths,write_report)
from run_phase164_dense import RUNTIME,launch,parser,release_api,render_frame

NAME="splat_apple_forward_experimental"
PACKAGE_FILES=("mlx_gs/renderer/mlx3d_cpp_compat.py","mlx_gs/renderer/experimental_m4.py",
               str(FAST.relative_to(ROOT)))
WHEEL_ENV="SPLAT_PHASE169_WHEEL"


def verify_wheel(path):
    with zipfile.ZipFile(path) as archive:
        if archive.testzip() is not None:
            raise ValueError("Candidate wheel CRC mismatch")
        files={name for name in archive.namelist() if not name.endswith("/")}
        if {name for name in files if name.endswith(".py")}!=set(PACKAGE_FILES):
            raise ValueError("Unexpected candidate Python wheel files")
        for name in PACKAGE_FILES:
            import hashlib
            if hashlib.sha256(archive.read(name)).hexdigest()!=digest(ROOT/name):
                raise ValueError(f"Candidate wheel changed protected file: {name}")
        meta=next(name for name in files if name.endswith(".dist-info/METADATA"))
        requirements=archive.read(meta).decode().splitlines()
        for dep in ("mlx==0.32.4","mlx-metal==0.32.4","mlx3d==0.3.0","numpy==2.4.2"):
            if f"Requires-Dist: {dep}" not in requirements:
                raise ValueError(f"Pinned artifact metadata missing {dep}")
        license_files=sorted(name for name in files if "/licenses/" in name)
        if not any("MLX3D" in name for name in license_files):
            raise ValueError("The protected source's original license is missing")
        return dict(sha256=digest(path),files=sorted(files),licenses=license_files)


def build(args):
    out,logs=output_paths(args.out)
    report=dict(status="INCOMPLETE",runtime=metadata(),steps=[])
    try:
        with isolated_runtime(logs,native_build=True) as (py,tmp,env):
            stage=tmp/"staged forward renderer"
            stage.mkdir()
            for name in PACKAGE_FILES:
                target=stage/name
                target.parent.mkdir(parents=True,exist_ok=True)
                shutil.copyfile(ROOT/name,target)
            for name in ("LICENSE","LICENSE.md","LICENSE.txt"):
                source=ROOT/name
                if source.is_file():
                    shutil.copyfile(source,stage/name)
                    break
            else:
                (stage/"NOTICE").write_text(
                    "Private experimental build for local qualification. The source checkout has "
                    "no top-level project license file. This artifact does not grant distribution rights.\n")
            wheelhouse=tmp/"license-wheel"
            cached=cached_wheelhouse(["mlx3d==0.3.0"],wheelhouse,logs/"license_wheel_cache.json")
            third_party=wheelhouse/cached["mlx3d"]["filename"]
            if digest(third_party)!=EXPECTED_WHEEL:
                raise ValueError("Third-party license wheel digest differs")
            with zipfile.ZipFile(third_party) as original:
                names=[name for name in original.namelist() if "LICENSE" in Path(name).name.upper()
                       and ".dist-info/" in name]
                if not names:
                    raise ValueError("MLX3D license file is absent")
                for i,name in enumerate(names):
                    (stage/f"LICENSE_MLX3D_{i}").write_bytes(original.read(name))
            (stage/"pyproject.toml").write_text("""[build-system]
requires = ["setuptools==80.10.2"]
build-backend = "setuptools.build_meta"

[project]
name = "splat-apple-forward-experimental"
version = "0.1.0"
description = "Source-verified experimental forward renderer for Apple M4"
requires-python = ">=3.13,<3.14"
dependencies = ["mlx==0.32.4", "mlx-metal==0.32.4", "mlx3d==0.3.0", "numpy==2.4.2"]
license-files = ["LICENSE*", "NOTICE*"]

[tool.setuptools.packages.find]
include = ["mlx_gs*", "Testing*"]
namespaces = true
""")
            wheels=logs/"wheel"
            wheels.mkdir()
            def step(name,argv):
                code=command(argv,logs/(name+".log"),env=env,cwd=tmp)
                report["steps"].append({"name":name,"returncode":code})
                if code:
                    raise RuntimeError(f"{name} failed: {code}")
            step("build_forward_wheel",[py,"-m","pip","--isolated","wheel","--no-build-isolation",
                                       "--no-deps","--no-index","--wheel-dir",wheels,stage])
            wheel,=wheels.glob(NAME+"-*.whl")
            report["artifact"]=verify_wheel(wheel)
            report["wheel"]=str(wheel)
            step("install_without_mlx3d",[py,"-m","pip","--isolated","install","--no-deps","--no-index",wheel])
            script=("import importlib.util; assert importlib.util.find_spec('mlx3d') is None\n"
                    "from mlx_gs.renderer import mlx3d_cpp_compat as adapter\n"
                    "assert callable(adapter.render_cpp_compat)\n"
                    "try: adapter._renderer_class()\n"
                    "except ModuleNotFoundError as exc: assert exc.name == 'mlx3d'\n"
                    "else: raise AssertionError('Missing optional runtime was accepted')\n")
            step("optional_dependency_missing",[py,"-I","-c",script])
            report["status"]="PASS"
    except Exception as exc:
        report["status"]="FAIL"
        report["error"]=f"{type(exc).__name__}: {exc}"
    write_report(out,report)
    print("PHASE169 BUILD",report["status"],report.get("wheel"),report.get("error",""),flush=True)
    return int(report["status"]!="PASS")


def jobs(_):
    artifact=Path(os.environ[WHEEL_ENV])
    return [dict(kind="wheel",workload="installed",density="small",block=0,mode="phase155",
                 seed=8670,wheel_sha256=digest(artifact))]


def worker(args):
    require_inherited_lease()
    import mlx.core as mx
    import numpy as np
    from types import SimpleNamespace

    job=json.loads(args.worker)
    wheel=Path(os.environ[WHEEL_ENV])
    identity=verify_wheel(wheel)
    if identity["sha256"]!=job["wheel_sha256"]:
        raise ValueError("Installed worker wheel identity differs")
    mx.set_cache_limit(6*2**30)
    with tempfile.TemporaryDirectory(prefix="splat_forward_install ") as directory:
        root=Path(directory).resolve()
        rc=command([sys.executable,"-m","pip","--isolated","install","--no-index",
                    "--no-deps","--target",root,wheel],args.out.with_name("wheel_install.log"),cwd=root)
        if rc:
            raise RuntimeError("Disposable forward wheel install failed")
        sys.path.insert(0,str(root))
        from mlx_gs.renderer import experimental_m4
        from mlx_gs.renderer import mlx3d_cpp_compat as api
        if not Path(experimental_m4.__file__).resolve().is_relative_to(root) or not Path(api.__file__).resolve().is_relative_to(root):
            raise ValueError("Wheel test fell back to source checkout")
        if digest(experimental_m4.__file__)!=RUNTIME:
            raise ValueError("Installed Phase 155 runtime digest differs")
        native=api._renderer_class()
        local=Path(sys.modules[native.__module__].__file__).resolve()
        if not local.is_relative_to(root) or digest(local)!=digest(FAST):
            raise ValueError("Wheel native source did not load from the installed artifact")
        gs=dict(means=mx.array([[0.,0.,3.],[.1,.1,3.2]]),scales=mx.full((2,3),-2.),
                quaternions=mx.array([[1.,0.,0.,0.]]*2),opacities=mx.zeros((2,1)),
                sh_coeffs=mx.full((2,1,3),.3))
        view=SimpleNamespace(W=1280,H=720,fx=980.,fy=980.,cx=640.,cy=360.,W2C=mx.eye(4))
        renderer=experimental_m4.ExperimentalM4Renderer(gs,supported_device=True)
        reference=release_api().PersistentCppCompatRenderer(gs)
        first=render_frame(mx,np,renderer,view,"installed")
        gold=render_frame(mx,np,reference,view,"reference")
        if first["rgb"]!=gold["rgb"]:
            raise ValueError("Installed forward runtime RGB differs")
        try:
            renderer.render(SimpleNamespace(**{**view.__dict__,"W":0}))
        except ValueError:
            pass
        else:
            raise ValueError("Installed runtime accepted invalid camera")
        again=render_frame(mx,np,renderer,view,"valid_retry")
        if again["rgb"]!=first["rgb"]:
            raise ValueError("Installed runtime did not recover after camera rejection")
    write_report(args.out,dict(status="PASS",job=job,invariants=invariants(),runtime=metadata(),
        dependency_inventory_sha=hash_inventory(inventory()),artifact=identity,
        frames=[first,again],output_checksums={f["tag"]:f["rgb"] for f in (first,again)}))
    return 0


def summarize(rows,phase):
    return [dict(artifact=r["artifact"],checks=sorted(r["output_checksums"]))
            for r in indexed(rows,jobs(phase)).values()]


if __name__=="__main__":
    p=parser()
    p.add_argument("--build",action="store_true")
    p.add_argument("--wheel",type=Path)
    args=p.parse_args()
    if args.worker:
        sys.exit(worker(args))
    if args.build:
        sys.exit(build(args))
    if args.wheel is None:
        p.error("--wheel is required for installed GPU qualification")
    os.environ[WHEEL_ENV]=str(args.wheel.resolve(strict=True))
    sys.exit(launch(args,"169",Path(__file__).name,jobs,summarize,("run_phase164_dense.py",)))
