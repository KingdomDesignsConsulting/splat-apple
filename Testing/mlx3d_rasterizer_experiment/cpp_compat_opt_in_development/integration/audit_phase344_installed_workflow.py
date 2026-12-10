"""Offline reproducibility, isolated origin checks and CPU validation for the v2 workflow."""
import argparse
from contextlib import contextmanager
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import shutil
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

import audit_phase339_installed_workflow as v1audit
from audit_phase339_installed_workflow import INSPECT, PREPARED, RESUMED, require, run
import build_phase344_streamed_wheel as package
from qualification_common import HERE, ROOT, cached_wheelhouse, clean_env, digest, write_report

DOC=HERE/"phase291_320"
RESULTS=ROOT/"results/phase291-320"
STREAM=RESULTS/"phase341-streamed-kitchen-20261209-163521"
SPILL=RESULTS/"phase340-preflight-20261209-163532.fixtures/spill"
PROBE=DOC/"phase344_origin_probe.py"
SUITES=("test_prepared_train.py","test_preview_checkpoint.py","test_prepared_train_streamed.py")


def read(path):
    return json.loads(path.read_bytes())


def environment():
    return {k:v for k,v in clean_env().items() if not k.startswith(("PYTHON","DYLD_","PIP_","PHASE344_ORIGIN"))}


@contextmanager
def installed(wheel):
    """Both the CPU auditor and supervisor prepare the same separate venv before physical admission."""
    sources=package.source_inventory()
    with patch.object(v1audit,"METADATA",package.METADATA):
        v1audit.inspect_payload(wheel,sources)
    with TemporaryDirectory(prefix="splat344-installed-") as folder:
        work=Path(folder)
        cwd=work/"consumer"
        cwd.mkdir()
        env=environment()
        deps=cached_wheelhouse(package.REQUIREMENTS,work/"wheels",work/"dependencies.json")
        pins=read(DOC/"wheels.json")["wheels"]
        require(len(deps)==len(package.REQUIREMENTS) and all(deps[n]==pins[n] for n in deps),"Cached wheels differ")
        run([sys.executable,"-I","-m","venv",work/"venv"],cwd,env)
        py=work/"venv/bin/python"
        run([py,"-I","-c","from importlib.util import find_spec; assert find_spec('mlx_gs') is None"],cwd,env)
        run([py,"-I","-m","pip","--isolated","--disable-pip-version-check","install","--no-index","--no-cache-dir",
             "--only-binary=:all:","--find-links",work/"wheels",wheel],cwd,env)
        run([py,"-I","-m","pip","--isolated","check"],cwd,env)
        inventory=json.loads(run([py,"-I","-c",INSPECT,package.DIST],cwd,env).stdout)
        require(inventory["files"]==sources and inventory["version"]==package.VERSION and
                set(inventory["requirements"])==set(package.REQUIREMENTS),"Installed wheel contents differ")
        site=Path(run([py,"-I","-c","import sysconfig; print(sysconfig.get_path('purelib'))"],cwd,env).stdout.strip())
        require(site.resolve().is_relative_to((work/"venv").resolve()),"Unrelated interpreter")
        with (site/"splat344_origin_observer.py").open("xb") as f:
            f.write(PROBE.read_bytes())
        with (site/"splat344_origin_observer.pth").open("x") as hook:
            hook.write("import splat344_origin_observer\n")
        yield work, inventory


def origin_env(record):
    env=environment()
    env.update(PHASE344_ORIGIN_RECORD=str(record),PHASE344_EXCLUDED_CHECKOUT=str(ROOT.parents[1]))
    return env


def verify_origin(path,module,required):
    observed=read(path)
    check=observed["project_files"]
    known=package.source_inventory()
    require(observed["isolated"] and observed["venv"] and observed["main"]==module and
            observed["path_excludes_checkout"] and not observed["checkout_imports"] and not observed["errors"] and
            set(observed["search_path_classes"])=={"venv-site","base-stdlib","stdlib-extension","stdlib-zip"},
            "Child import provenance differs")
    require(set(required)<=check.keys() and all(known.get(k)==v for k,v in check.items()),
            "Missing installed implementation or unknown project origin")
    return observed


def exercise_observer(work):
    py=work/"venv/bin/python"
    cwd=work/"consumer"
    origin=work/"probe-negative.json"
    # A nonstandard empty path models a source override without reading any module from it.
    run([py,"-I","-c","import sys; sys.path.insert(0,sys.argv[1])",str(ROOT)],cwd,origin_env(origin),expected=86)
    negative=read(origin)
    require(not negative["path_excludes_checkout"] and "Nonstandard interpreter search path" in negative["errors"],
            "Origin observer did not reject injected source path")


def observed_validation(work,module,args,required):
    record=work/(module.rsplit(".",1)[1]+"-validation-origin.json")
    result=run([work/"venv/bin/python","-I","-m",module,*args,"--validate-only"],work/"consumer",origin_env(record))
    data=json.loads(result.stdout)
    require(data["status"]=="PASS" and data["mode"]=="validation","Invalid literal CLI validation")
    return dict(validation=data,origin=verify_origin(record,module,required))


def audit(dest,stream,spill):
    dest.mkdir(parents=True,exist_ok=False)
    wheel=package.build(dest)
    with TemporaryDirectory(prefix="splat344-rebuild-") as second:
        require(wheel.read_bytes()==package.build(Path(second)).read_bytes(),"Independent wheel builds differ")
    with installed(wheel) as (work,inventory):
        py=work/"venv/bin/python"
        cwd=work/"consumer"
        exercise_observer(work)
        legacy=v1audit.validate_commands(py,cwd,environment(),PREPARED,RESUMED)
        spec=package.profile()
        streamed=spec["streamed"]
        fixed=spec["corrected_preview"]
        require(digest(stream/"descriptor.json")==streamed["descriptor_sha256"] and
                digest(spill/"spill-v2.json")==fixed["descriptor_sha256"] and
                digest(spill/"spill.splat")==fixed["checkpoint_sha256"],"Authenticated fixtures differ")
        v1=observed_validation(work,"mlx_gs.prepared_train",["--descriptor",PREPARED/"descriptor.json",
                  "--descriptor-sha256",v1audit.PINS["descriptor.json"],"--prepared",PREPARED/"prepared.npz"],
                  ["prepared_train.py","preview_checkpoint.py","training/practical_checkpoint.py"])
        v2=observed_validation(work,"mlx_gs.prepared_train_streamed",["--descriptor",stream/"descriptor.json",
                  "--descriptor-sha256",streamed["descriptor_sha256"],"--prepared",stream/"prepared"],
                  ["prepared_train_streamed.py","prepared_train.py","preview_checkpoint.py"])
        preview=observed_validation(work,"mlx_gs.preview_checkpoint",["--descriptor",spill/"spill-v2.json",
                  "--descriptor-sha256",fixed["descriptor_sha256"],"--checkpoint",spill/"spill.splat"],
                  ["preview_checkpoint.py","training/practical_checkpoint.py"])
        require(v1["validation"]==legacy["fresh"] and v2["validation"]["identity"]==streamed["descriptor_sha256"] and
                v2["validation"]["target_validation"]=="all_views" and v2["validation"]["training_views"]==255 and
                v2["validation"]["prepared_sha256"]==streamed["prepared_sha256"] and
                preview["validation"]["renderer"]=="bounded-sh0-keyfix-v2" and
                preview["validation"]["checkpoint_sha256"]==fixed["checkpoint_sha256"],"Literal v2 or v1 result differs")
        tests=work/"isolated-tests/tests"
        tests.mkdir(parents=True)
        for n in SUITES:
            file=tests/n
            file.write_bytes(package.frozen_blob("tests/"+n))
            require(digest(file)==spec["test_sha256"][n],"Frozen test suite differs")
        output=run([py,"-I","-m","unittest","discover","-v","-s",tests],cwd,environment())
        passed=re.findall(r"^(test_\w+) \([^)]+\) \.\.\. ok$",output.stderr,re.M)
        require(sorted(passed)==sorted(spec["tests"]) and not list(cwd.iterdir()),"Missing tests or output side effect")
    return dict(phase=344,status="PASS",source_commit=spec["source_commit"],github_commit=spec["github_commit"],
                source_tree=spec["source_tree"],wheel_name=wheel.name,
                wheel_sha256=digest(wheel),builds=2,source_inventory=inventory["files"],
                isolated_inventory=inventory["distributions"],probe_sha256=digest(PROBE),
                origin_negative_control="rejected injected checkout path with exit 86",
                v1=legacy,module_readbacks=[v1,v2,preview],passed_tests=sorted(passed),
                scope="fresh offline installed CPU qualification; physical worker separately required")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--private-dir",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--stream-dir",type=Path,default=STREAM)
    p.add_argument("--spill-dir",type=Path,default=SPILL)
    args=p.parse_args()
    result=audit(args.private_dir.resolve(),args.stream_dir.resolve(),args.spill_dir.resolve())
    write_report(args.out,result)
    print("PASS",result["wheel_sha256"],len(result["passed_tests"]),"installed CPU tests")
