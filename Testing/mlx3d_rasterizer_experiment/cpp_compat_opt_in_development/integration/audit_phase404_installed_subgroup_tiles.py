"""Build readback and isolated CPU-only validation for the private Phase 404 wheel."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import audit_phase359_installed_workflow as installer
import build_phase404_subgroup_tiles_wheel as package
from phase403_kitchen_sustained_tiles import P376_PREFIX_SHA
from qualification_common import ROOT, digest, write_report
from run_phase376_directional_full_budget import STORE, V4

RESULTS = ROOT / "results/phase291-320"
PHASE376 = "phase376-directional-full-budget-20261209-180332_artifacts"
DESCRIPTOR = "phase376-directional-full-budget-fixture-20261209-180126/descriptor.json"
STORE_DIR = "phase341-streamed-kitchen-20261209-163521/prepared"
PREFIX = "real_directional-budget_4096x640x480_1_to-119.private/model.splat"
STOCK = "mlx_gs.prepared_train_streamed"
COMPACT = "mlx_gs.prepared_train_compact_loss"
FORBIDDEN = {"training/deterministic_shape.py", "training/deterministic_shape_keyfix.py",
             "training/deterministic_shape_directional.py", "training/compact_loss_experimental.py",
             "renderer/projected_metal.py"}


def invoke(work, launch, args, label, required, expected_error=None):
    record = work / f"{label}.origin.json"
    cmd = [work / "venv/bin/python", "-I", *launch, *args]
    output = installer.run(cmd, work / "consumer", installer.prior.origin_env(record),
                           expected=0 if expected_error is None else 1)
    module = launch[1] if launch[0] == "-m" else None
    origin = installer.provenance(record, module, required)
    package.require(not FORBIDDEN.intersection(origin["project_files"]) and not list((work / "consumer").iterdir()),
                    "CPU validation imported the native route or changed its environment")
    if expected_error is not None:
        package.require(not output.stdout and expected_error in output.stderr, "Unexpected CPU refusal")
        return dict(refusal=expected_error, origin=origin, origin_sha256=digest(record))
    data = json.loads(output.stdout)
    return dict(receipt=data, origin=origin, origin_sha256=digest(record))


def audit(wheel, phase403_report, phase403_sha, results, base_wheel):
    gate = package.eligibility(phase403_report, phase403_sha)
    baseline = package.base_wheel_path(base_wheel)
    with TemporaryDirectory(prefix="splat404-rebuild-") as directory:
        rebuilt = package.build(directory, phase403_report, phase403_sha, base_wheel)
        package.require(wheel.name == rebuilt.name and wheel.read_bytes() == rebuilt.read_bytes(),
                        "Independent wheel rebuild differs")
    descriptor, store, prefix = results / DESCRIPTOR, results / STORE_DIR, results / PHASE376 / PREFIX
    package.require(digest(descriptor) == V4 and digest(store / "manifest.json") == STORE
                    and digest(prefix) == P376_PREFIX_SHA, "Frozen Kitchen CPU inputs differ")
    args = ["--descriptor", descriptor, "--descriptor-sha256", V4,
            "--prepared", store, "--resume", prefix, "--resume-sha256", P376_PREFIX_SHA]
    same = {}
    with patch.object(installer, "package", package), installer.installed(wheel) as (work, inventory):
        installer.prior.exercise_observer(work)
        project = ("prepared_train.py", "preview_checkpoint.py", "training/practical_checkpoint.py")
        for mod, members in ((STOCK, ()), (COMPACT, ("prepared_train_compact_loss.py",)),
                             (package.ENTRY, ("prepared_train_compact_loss.py", package.ENTRY_PATH, package.SHADER_PATH))):
            label = mod.split(".")[-1]
            same[label] = invoke(work, ["-m", mod], [*args, "--validate-only"], label,
                                 ("prepared_train_streamed.py", *project, *members))
        first = same["prepared_train_streamed"]["receipt"]
        package.require(all(value["receipt"] == first for value in same.values())
                        and first["status"] == "PASS" and first["mode"] == "validation"
                        and first["version"] == 4 and first["start_step"] == 119
                        and first["target_validation"] == "all_views" and first["training_views"] == 255,
                        "Stock, Phase 390 and Phase 404 CPU receipts differ")
        wrong = list(args)
        wrong[wrong.index("--descriptor-sha256") + 1] = "0" * 64
        invalid = invoke(work, ["-m", package.ENTRY], [*wrong, "--validate-only"], "wrong-descriptor",
                         (package.ENTRY_PATH,), "SHA-256 mismatch")
        dry_output = work / "forbidden-native-output"
        missing = invoke(work, ["-m", package.ENTRY], [*args, "--steps", "1", "--out", dry_output],
                         "missing-lease", (package.ENTRY_PATH,), "requires its admitting parent and inherited GPU lease")
        package.require(not dry_output.exists(), "Missing-lease refusal published an output")
        inspect = """
import ast
from contextlib import redirect_stderr
import json
from hashlib import sha256
from importlib.resources import files
from io import StringIO
import sys
from mlx_gs.prepared_train_subgroup_tiles import main, verified_shader
from mlx_gs.training import subgroup_tiles_experimental as payload
tile, header = verified_shader()
training = files("mlx_gs.training")
shape = ast.parse(training.joinpath("deterministic_shape.py").read_text())
keyfix = ast.parse(training.joinpath("deterministic_shape_keyfix.py").read_text())
assert any(isinstance(node, ast.ImportFrom) and node.module == "mlx_gs.training.deterministic_shape"
    and any(item.name == "_backward" and item.asname is None for item in node.names) for node in keyfix.body)
backward, = (node for node in shape.body if isinstance(node, ast.FunctionDef) and node.name == "_backward")
assert any(isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "backward_kernels"
    for node in ast.walk(backward))
assert not any(k == "mlx" or k.startswith("mlx.") for k in sys.modules)
payload.TILE_SOURCE += " "
diagnostic = StringIO()
with redirect_stderr(diagnostic):
    assert main(["--validate-only"]) == 1
assert "shader or Metal header differs" in diagnostic.getvalue()
assert not any(k == "mlx" or k.startswith("mlx.") for k in sys.modules)
print(json.dumps(dict(status="PASS", altered_payload_rejected=True, native_imports=0,
    installed_kernel_wiring_verified=True,
    tile_sha256=sha256(tile.encode()).hexdigest(), header_sha256=sha256(header.encode()).hexdigest())))
"""
        shader = invoke(work, ["-c", inspect], [], "shader-readback", (package.ENTRY_PATH, package.SHADER_PATH))
        package.require(shader["receipt"] == dict(status="PASS", altered_payload_rejected=True, native_imports=0,
                        installed_kernel_wiring_verified=True,
                        tile_sha256=package.TILE_SHA256, header_sha256=package.HEADER_SHA256),
                        "Installed shader CPU digest or negative readback differs")
    package.require(digest(baseline) == package.BASE_SHA256, "Private Phase 390 wheel changed")
    return dict(phase=404, status="PASS", scope="isolated CPU wheel validation", wheel_sha256=digest(wheel),
                reproducible_builds=2, inherited_modules=32, qualification=gate, verified_inventory=inventory,
                base_wheel_sha256=package.BASE_SHA256, base_wheel_unchanged=True,
                validations=same, wrong_descriptor=invalid, missing_lease=missing, installed_shader=shader,
                native_execution=False, source_image_reads=0, dev_reads=0, final_reads=0)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--wheel", type=Path, required=True)
    cli.add_argument("--base-wheel", type=Path)
    cli.add_argument("--phase403-report", type=Path, required=True)
    cli.add_argument("--phase403-report-sha256", required=True)
    cli.add_argument("--results-root", type=Path, default=RESULTS)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    result = audit(args.wheel.resolve(strict=True), args.phase403_report, args.phase403_report_sha256,
                   args.results_root.resolve(strict=True), args.base_wheel)
    write_report(args.out, result)


if __name__ == "__main__":
    main()
