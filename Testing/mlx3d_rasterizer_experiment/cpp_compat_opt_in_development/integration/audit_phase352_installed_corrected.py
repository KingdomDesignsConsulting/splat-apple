"""Verify reproducible corrected workflow wheels and their offline CPU contract."""
import argparse
import ast
import base64
from contextlib import contextmanager
import csv
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
import platform
import re
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch
from zipfile import ZipFile

import audit_phase344_installed_workflow as prior
from audit_phase339_installed_workflow import require, run
import build_phase344_streamed_wheel as legacy_package
import build_phase352_corrected_wheel as package
from qualification_common import ROOT, digest, write_report

RESULTS = ROOT / "results/phase291-320"
BASE = "phase345-corrected-streams-20261209-165311"
TRAIN = "mlx_gs.prepared_train_streamed"
RENDER = "mlx_gs.preview_checkpoint"
BACKEND = "deterministic-sh0-keyfix-v2"
RENDERER = "bounded-sh0-keyfix-v2"


def fixture(case, results=RESULTS):
    """Authenticate original reference bytes and receipt bindings by role."""
    profile = package.profile()
    pins = profile["cases"][case]
    report = results / (BASE + ".json")
    require(digest(report) == profile["phase345_report"] and prior.read(report)["status"] == "PASS",
            "Phase 345 supervisor result changed")
    source = results / "phase345-prepared-streams/fixtures"
    work = results / (BASE + "_artifacts")
    info = dict(descriptor=source / (case + "-v3.json"))
    label = "real_kitchen_4096x640x480" if case == "kitchen" else "synthetic_spill_128x32x16"
    info["storage"] = (results / "phase341-streamed-kitchen-20261209-163521/prepared" if case == "kitchen"
                       else source / "spill-storage")
    info["prepared"] = info["storage"] / "manifest.json"
    info["before"] = work / (label + "_1_before-edit.private/model.splat")
    info["endpoint"] = work / (label + "_0_reference.private/model.splat")
    info["resumed"] = work / (label + "_2_resumed.private/model.splat")
    info["resume_receipt"] = work / (label + "_2_resumed.private/receipt.json")
    info["preview_descriptor"] = work / (label + "_2_resumed.private/preview.json")
    info["preview_png"] = work / (label + "_3_preview.private/preview.png")
    info["preview_receipt"] = work / (label + "_3_preview.private/receipt.json")
    require(all(digest(path) == pins["endpoint" if key == "resumed" else key]
                for key, path in info.items() if key != "storage"), "Retained Phase 345 reference differs: " + case)
    return pins, info


def verify_archive(wheel):
    """Check exact encoded metadata and every member bound by RECORD."""
    info = package.PACKAGE + ".dist-info/"
    with ZipFile(wheel) as archive:
        require(archive.read(info + "WHEEL").decode().splitlines() ==
                ["Wheel-Version: 1.0", "Root-Is-Purelib: true", "Tag: " + package.TAG],
                "Wheel tag differs from its platform contract")
        table = list(csv.reader(StringIO(archive.read(info + "RECORD").decode())))
        require(len(table) == len(archive.namelist()) == 28 and len({r[0] for r in table}) == 28 and
                {r[0] for r in table} == set(archive.namelist()), "Incomplete wheel RECORD")
        for name, bound, size in table:
            data = archive.read(name)
            if name == info + "RECORD":
                require(not bound and not size, "RECORD binds itself")
            else:
                checksum = base64.urlsafe_b64encode(sha256(data).digest()).decode().rstrip("=")
                require(bound == "sha256=" + checksum and size == str(len(data)), "RECORD mismatch: " + name)


@contextmanager
def installed(wheel):
    """Reuse the previous isolated installer without changing its archived source."""
    require(sys.implementation.name == "cpython" and sys.version_info[:2] == (3, 13) and
            platform.machine() == "arm64" and platform.mac_ver()[0].split(".")[0] == "26",
            "Phase 352 requires CPython 3.13 on macOS 26 arm64")
    require(wheel.name == f"{package.PACKAGE}-{package.TAG}.whl", "Unexpected corrected workflow wheel")
    verify_archive(wheel)
    with patch.object(prior, "package", package), prior.installed(wheel) as ready:
        yield ready


def verify_origin(path, module, required):
    with patch.object(prior, "package", package):
        return prior.verify_origin(path, module, required)


def resolver_controls(work, wheel):
    py = work / "venv/bin/python"
    env = prior.environment()
    allowed = ("macosx_26_0_arm64", "3.13")
    excluded = (("macosx_14_0_arm64", "3.13"), ("macosx_26_0_x86_64", "3.13"),
                ("macosx_26_0_arm64", "3.12"))
    outcomes = []
    for index, (plat, version) in enumerate((allowed, *excluded)):
        out = work / ("resolver-" + str(index))
        out.mkdir()
        argv = [py, "-I", "-m", "pip", "--isolated", "--disable-pip-version-check", "download",
                "--no-index", "--no-cache-dir", "--only-binary=:all:", "--find-links", wheel.parent,
                "--no-deps", "--platform", plat, "--implementation", "cp", "--python-version", version,
                "--dest", out, f"{package.DIST}=={package.VERSION}"]
        result = run(argv, work / "consumer", env, expected=0 if index == 0 else 1)
        if index == 0:
            require(list(out.iterdir()) == [out / wheel.name] and digest(out / wheel.name) == digest(wheel),
                    "Supported target did not resolve the frozen wheel")
        else:
            require(not list(out.iterdir()) and "ERROR:" in result.stderr and
                    ("No matching distribution" in result.stderr or "requires a different Python" in result.stderr),
                    "Unsupported target did not fail resolution cleanly")
        outcomes.append(dict(platform=plat, python=version, resolved=index == 0))
    return outcomes


def train_argv(pins, files):
    return ["--descriptor", files["descriptor"], "--descriptor-sha256", pins["descriptor"],
            "--prepared", files["storage"], "--resume", files["before"], "--resume-sha256", pins["before"]]


def preview_argv(pins, files):
    return ["--descriptor", files["preview_descriptor"], "--descriptor-sha256", pins["preview_descriptor"],
            "--checkpoint", files["endpoint"]]


def literal(work, module, argv, label, expected=0, message=None):
    origin = work / (label + ".origin.json")
    data = run([work / "venv/bin/python", "-I", "-m", module, *argv, "--validate-only"],
               work / "consumer", prior.origin_env(origin), expected=expected)
    required = ["training/keyfix_identity.py", "preview_checkpoint.py", "training/practical_checkpoint.py"]
    if module == TRAIN:
        required.extend(("prepared_train_streamed.py", "prepared_train.py"))
    observed = verify_origin(origin, module, required)
    require("training/deterministic_shape_keyfix.py" not in observed["project_files"],
            "CPU validation loaded the native training implementation")
    if expected:
        require(message in data.stderr and not data.stdout, "Unexpected negative CLI result: " + label)
        return dict(rejected=True, origin=observed)
    validation = json.loads(data.stdout)
    require(validation["status"] == "PASS" and validation["mode"] == "validation",
            "Expected validated input receipt")
    return dict(validation=validation, origin=observed)


def check_fixture(work, case, reference):
    pins, files = reference
    training = literal(work, TRAIN, train_argv(pins, files), case + "-training")
    preview = literal(work, RENDER, preview_argv(pins, files), case + "-preview")
    resume, frame = training["validation"], preview["validation"]
    identity = BACKEND + ":" + pins["descriptor"]
    require(resume["version"] == 3 and resume["backend"] == BACKEND and
            resume["identity"] == frame["identity"] == identity and resume["training_descriptor_sha256"] == pins["descriptor"] and
            resume["prepared_sha256"] == pins["prepared"] and resume["resume_sha256"] == pins["before"] and
            resume["target_validation"] == "all_views" and resume["training_views"] == (255 if case == "kitchen" else 2) and
            resume["start_step"] == (119 if case == "kitchen" else 1) and frame["renderer"] == RENDERER and
            frame["checkpoint_sha256"] == pins["endpoint"] and frame["step"] == resume["start_step"] + (2 if case == "kitchen" else 1),
            "Installed corrected CPU receipt differs")
    return dict(training=training, preview=preview)


def negative_controls(work, reference, results):
    pins, files = reference
    prior_profile = legacy_package.profile()
    legacy = prior_profile["streamed"]
    legacy_path = results / "phase341-streamed-kitchen-20261209-163521/descriptor.json"
    legacy_history = results / Path(legacy["previous_dir"]).name
    legacy_checkpoint = legacy_history / legacy["before_path"] / "model.splat"
    require(digest(legacy_path) == legacy["descriptor_sha256"] and digest(legacy_checkpoint) == legacy["resume_sha256"],
            "Legacy fixture is unavailable")
    args = train_argv(pins, files)
    old_input = ["--descriptor", legacy_path, "--descriptor-sha256", legacy["descriptor_sha256"], *args[4:]]
    old_model = [*args[:-4], "--resume", legacy_checkpoint, "--resume-sha256", legacy["resume_sha256"]]
    return {
        "legacy_descriptor_corrected_resume": literal(work, TRAIN, old_input, "downgraded-descriptor",
                                                        expected=1, message="Checkpoint identity"),
        "corrected_descriptor_legacy_resume": literal(work, TRAIN, old_model, "legacy-model",
                                                        expected=1, message="Checkpoint identity"),
        "corrected_resume_digest": literal(work, TRAIN, [*args[:-1], "0" * 64], "bad-resume-hash",
                                             expected=1, message="SHA-256 mismatch"),
    }


def test_suite(work, spec):
    tests = work / "suite"
    tests.mkdir()
    names = []
    for name, expected in spec["test_sha256"].items():
        data = package.frozen_blob("tests/" + name)
        require(sha256(data).hexdigest() == expected, "Frozen test blob changed")
        (tests / name).write_bytes(data)
        names.extend(n.name for n in ast.walk(ast.parse(data)) if isinstance(n, ast.FunctionDef)
                     and n.name.startswith("test_"))
    output = run([work / "venv/bin/python", "-I", "-m", "unittest", "discover", "-v", "-s", tests],
                 work / "consumer", prior.environment())
    passed = re.findall(r"^(test_\w+) \([^)]+\) \.\.\. ok$", output.stderr, re.M)
    require(sorted(passed) == sorted(names) and not list((work / "consumer").iterdir()),
            "Frozen suite discovery or installed outcome differs")
    return sorted(passed)


def audit(destination, results):
    destination.mkdir(parents=True, exist_ok=False)
    wheel = package.build(destination)
    with TemporaryDirectory(prefix="splat352-rebuild-") as other:
        require(wheel.read_bytes() == package.build(Path(other)).read_bytes(), "Two wheel builds differ")
    with installed(wheel) as (work, inventory):
        prior.exercise_observer(work)
        platform_controls = resolver_controls(work, wheel)
        references = {case: fixture(case, results) for case in package.profile()["cases"]}
        positive = {case: check_fixture(work, case, ref) for case, ref in references.items()}
        negative = negative_controls(work, references["kitchen"], results)
        legacy = prior.v1audit.validate_commands(work / "venv/bin/python", work / "consumer", prior.environment(),
                                                  prior.PREPARED, prior.RESUMED)
        passed = test_suite(work, package.profile())
    spec = package.profile()
    return dict(phase=352, status="PASS", git_commit=spec["github_commit"], source_tree=spec["source_tree"],
                wheel_name=wheel.name, wheel_sha256=digest(wheel), builds=2, source_inventory=inventory["files"],
                isolated_inventory=inventory["distributions"], platform_targets=platform_controls,
                requires_python=">=3.13,<3.14", origin_negative_control="rejected injected checkout path with exit 86",
                probe_sha256=digest(prior.PROBE), corrected=positive, negative=negative, legacy=legacy,
                phase345_report_sha256=spec["phase345_report"], passed_tests=passed,
                scope="offline corrected training and preview CPU qualification")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--private-dir", type=Path, required=True)
    parser.add_argument("--results-dir", type=Path, default=RESULTS)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = audit(args.private_dir.resolve(), args.results_dir.resolve())
    write_report(args.out, report)
    print("PASS", report["wheel_sha256"], len(report["passed_tests"]), "installed CPU tests")
