"""Offline clean-venv CPU qualification for the private Phase 339 wheel."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from build_phase339_prepared_wheel import DIST, FILES, METADATA, REQUIREMENTS, SOURCE_COMMIT, build, frozen_blob, source_inventory
from qualification_common import HERE, ROOT, cached_wheelhouse, digest, write_report

BASE = ROOT / "results/phase291-320"
PREPARED = BASE / "phase336-prepared-kitchen-20261209-161203"
RESUMED = BASE / "phase337-prepared-restart-20261209-161817_artifacts/real_prepared-restart_4096x256x192_2_resumed.private"
PINS = {
    "descriptor.json": "e153bbb70119fcb1b5652fc5473f559bbf46dbf406b68dd888ff7ae41df5dd82",
    "prepared.npz": "f693d19fa3f576f007dd181e5cc98245653192e7ed64a349e094a57893b12300",
    "model.splat": "adf519fde227e28c3c159bc981205562c7d7fb19a7e74da66d5b0b76caf00a57",
    "preview.json": "ed2551c8b806d73783153ea12ac6919effc5d57ed5ea42e87e84313c728f1f14",
}
SUITES = ("test_prepared_train.py", "test_preview_checkpoint.py")
INSPECT = """
from hashlib import sha256
from importlib import metadata, util
import json, sys, sysconfig
from pathlib import Path
import mlx_gs.prepared_train, mlx_gs.preview_checkpoint
dist = metadata.distribution(sys.argv[1])
site = Path(sysconfig.get_paths()['purelib']).resolve()
assert site.is_relative_to(Path(sys.prefix).resolve()) and sys.prefix != sys.base_prefix
assert all(Path(module.__file__).resolve().is_relative_to(site)
           for name,module in sys.modules.items() if name=='mlx_gs' or name.startswith('mlx_gs.'))
assert 'mlx.core' not in sys.modules and util.find_spec('mlx3d') is None and util.find_spec('torch') is None
files = {str(p).removeprefix("mlx_gs/"): sha256(Path(dist.locate_file(p)).read_bytes()).hexdigest()
         for p in dist.files if str(p).startswith("mlx_gs/") and p.suffix==".py"}
print(json.dumps(dict(files=files,requirements=dist.requires,version=dist.version,
                      distributions={d.metadata['Name'].lower():d.version for d in metadata.distributions()})))
"""


def require(condition, message):
    if not condition:
        raise ValueError(message)


def run(argv, cwd, env, expected=0):
    result = subprocess.run(argv, cwd=cwd, env=env, capture_output=True, text=True, timeout=240)
    if result.returncode != expected:
        raise RuntimeError(f"Command {Path(argv[0]).name} returned {result.returncode}: {result.stderr[-2000:]}")
    return result


def inspect_payload(wheel, sources):
    with ZipFile(wheel) as archive:
        names = archive.namelist()
        info = wheel.name.split("-py3-")[0] + ".dist-info"
        allowed = {"mlx_gs/" + name for name in sources} | {info + "/" + n for n in ("METADATA","WHEEL","RECORD")}
        require(len(names)==len(allowed) and set(names)==allowed, "Wheel contains unexpected files")
        require(archive.read(info+"/METADATA").decode()==METADATA, "Wheel metadata differs")
        for name, expected in sources.items():
            require(sha256(archive.read("mlx_gs/"+name)).hexdigest()==expected, "Wheel source differs: "+name)


def validate_commands(py, cwd, env, fixture, resumed):
    files = {name:(resumed if name in ("model.splat","preview.json") else fixture)/name for name in PINS}
    require({name:digest(path) for name,path in files.items()}==PINS, "Input artifacts differ from P336/P337")
    modes = {}
    for tag, module, descriptor, input_flag, input_name in [
        ("fresh","prepared_train","descriptor.json","--prepared","prepared.npz"),
        ("resumed","prepared_train","descriptor.json","--prepared","prepared.npz"),
        ("preview","preview_checkpoint","preview.json","--checkpoint","model.splat"),
    ]:
        base = [py,"-I","-m","mlx_gs."+module,"--validate-only","--descriptor",files[descriptor],
                input_flag,files[input_name],"--descriptor-sha256"]
        tail = ["--resume",files["model.splat"],"--resume-sha256",PINS["model.splat"]] if tag=="resumed" else []
        data = json.loads(run([*base,PINS[descriptor],*tail],cwd,env).stdout)
        require(data["status"]=="PASS" and data["mode"]=="validation" and data["identity"]==PINS["descriptor.json"],
                "Validation receipt differs: "+tag)
        if tag=="preview":
            require(data["camera_id"]=="train-0090" and data["step"]==121 and data["checkpoint_sha256"]==PINS["model.splat"],
                    "Wrong selected checkpoint or camera")
        else:
            require(data["training_views"]==255 and data["start_step"]==(121 if tag=="resumed" else 0) and
                    data["prepared_sha256"]==PINS["prepared.npz"],"Incorrect training validation")
        modes[tag] = data
        if tag!="resumed":
            result=run([*base,"0"*64],cwd,env,expected=1)
            require("SHA-256 mismatch" in result.stderr and not result.stdout,"Incorrect negative CLI result")
    require(not list(cwd.iterdir()),"Validation wrote to the empty consumer directory")
    return modes


def audit(dest, fixture, resumed):
    dest.mkdir(parents=True, exist_ok=False)
    env = {k:v for k,v in os.environ.items() if not k.startswith(("PYTHON","PIP_","DYLD_"))}
    env["PYTHONDONTWRITEBYTECODE"]="1"
    verified = source_inventory()
    with TemporaryDirectory(prefix="splat339-install-") as temp:
        work = Path(temp)
        cwd = work/"consumer"
        cwd.mkdir()
        first = build(dest)
        second = build(work)
        require(first.read_bytes()==second.read_bytes(),"Two independent wheel builds differ")
        inspect_payload(first,verified)
        wheels = work/"wheels"
        cached = cached_wheelhouse(REQUIREMENTS,wheels,work/"dependencies.json")
        evidence = json.loads((HERE/"phase291_320/wheels.json").read_text())
        for req in REQUIREMENTS:
            name = req.split("==")[0]
            require(cached.get(name)==evidence["wheels"][name],"Missing or changed dependency: "+name)
        venv = work/"venv"
        run([sys.executable,"-I","-m","venv",venv],cwd,env)
        py = venv/"bin/python"
        run([py,"-I","-c","from importlib.util import find_spec; assert find_spec('mlx_gs') is None"],cwd,env)
        run([py,"-I","-m","pip","--isolated","--disable-pip-version-check","install","--no-index","--no-cache-dir",
             "--only-binary=:all:","--find-links",wheels,first],cwd,env)
        run([py,"-I","-m","pip","--isolated","check"],cwd,env)
        installed = json.loads(run([py,"-I","-c",INSPECT,DIST],cwd,env).stdout)
        require(installed["files"]==verified and set(installed["requirements"])==set(REQUIREMENTS),
                "Installed payload or dependency metadata differs")
        modes = validate_commands(py,cwd,env,fixture,resumed)
        tests = work/"isolated-tests"/"tests"
        tests.mkdir(parents=True)
        for name in SUITES:
            (tests/name).write_bytes(frozen_blob("tests/"+name))
        output = run([py,"-I","-m","unittest","discover","-v","-s",tests],cwd,env)
        completed = re.findall(r"^(test_\w+) \([^)]+\) \.\.\. ok$",output.stderr,re.M)
        require(len(completed)==29 and len(set(completed))==29 and "Ran 29 tests" in output.stderr,
                "Unexpected installed test discovery count or outcome")
        return dict(phase=339,status="PASS",scope="offline installed CPU contract; no physical worker",
                    source_commit=SOURCE_COMMIT, wheel_name=first.name,wheel_sha256=digest(first),
                    reproducible_builds=2,source_inventory=verified,dependencies={k:v["sha256"] for k,v in cached.items()},
                    isolated_inventory=installed["distributions"],validated_cli=modes,negative_cli_hash_checks=2,
                    source_test_sha256={n:digest(tests/n) for n in SUITES},passed_tests=sorted(completed))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--private-dir",type=Path,required=True)
    parser.add_argument("--prepared-dir",type=Path,default=PREPARED)
    parser.add_argument("--resumed-dir",type=Path,default=RESUMED)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    record=audit(args.private_dir.resolve(),args.prepared_dir.resolve(),args.resumed_dir.resolve())
    write_report(args.out,record)
    print("PASS",record["wheel_sha256"],len(record["passed_tests"]),"installed CPU tests")
