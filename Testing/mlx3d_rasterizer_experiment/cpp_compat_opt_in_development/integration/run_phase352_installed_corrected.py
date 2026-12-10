"""Qualify the installed corrected trainer and preview with serialized M4 workers."""
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import sys
from time import sleep
from unittest.mock import patch

import audit_phase344_installed_workflow as prior_cpu
import audit_phase352_installed_corrected as cpu
import build_phase352_corrected_wheel as package
import phase191_training_lease as training_lease
import run_phase181_matched_capacity as admission
import run_phase344_installed_v2 as prior
from phase138_checkpoint import hash_inventory
from phase140_gpu_lease import require_inherited_lease
from phase147_evidence import indexed
from qualification_common import digest, invariants, inventory, metadata, write_report
from run_phase140_143 import label
from run_phase164_dense import parser
from run_phase231_foundation import campaign
from run_phase261_integrated import SOURCES
from run_phase297_replay import check
from run_phase334_kitchen_final import DOC, GPU_CEILING, shared_admission

STAGE = "352"
WHEEL = "87906399f1f57a2a813e813f233cfa506bbf1a20685ddde38e64f50269337706"
PROFILE = "b44b6f77aaadfc2607d931b390a29c0826df39a8ab25bd6423e773b537fb97de"
CPU = "a9ce1fa990796eeaee737d95fda8f90a8ff025ab84d924470363c7ea5efb2d11"
CONTRACT = "phase291_320/PHASE352_INSTALLED_CORRECTED_CONTRACT.md"
CPU_RECEIPT = "phase352_installed_cpu_receipt.json"


def jobs(stage):
    file = DOC / CPU_RECEIPT
    check(stage == STAGE and GPU_CEILING == 15 and digest(file) == CPU and digest(package.PROFILE) == PROFILE,
          "Frozen CPU receipt, source profile or admission policy changed")
    receipt = prior_cpu.read(file)
    check(receipt["status"] == "PASS" and receipt["wheel_sha256"] == WHEEL and
          receipt["source_inventory"] == package.source_inventory() and receipt["probe_sha256"] == digest(prior_cpu.PROBE),
          "Wheel source inventory or observer differs from the CPU proof")
    return [dict(stage=stage, kind=kind, workload="installed-corrected", density=density,
                 block=block, mode=role, seed=seed, gpu_ceiling=GPU_CEILING,
                 wheel_sha256=WHEEL, source_profile_sha256=PROFILE)
            for block, (kind, density, role, seed) in enumerate((
                ("real", "4096x640x480", "resumed", 20402),
                ("synthetic", "128x32x16", "spill-preview", 345),
            ))]


def launch(directory, name, fd, module, argv, required):
    """Reuse the existing lease, empty consumer cwd, RSS and installed-origin check."""
    with patch.object(prior, "package", package), patch.object(prior_cpu, "package", package):
        return prior.launch(directory, name, fd, module, argv, required)


def resumed(directory, name, fd, out, reference):
    pins, files = reference
    argv = [*cpu.train_argv(pins, files), "--steps", "2", "--preview-camera", "train-0090", "--out", out]
    run, data = launch(directory, name, fd, cpu.TRAIN, argv,
                       ["prepared_train_streamed.py", "prepared_train.py", "preview_checkpoint.py",
                        "training/deterministic_shape_keyfix.py", "training/bounded_tiles_keyfix.py",
                        "training/keyfix_identity.py", "renderer/projected_metal.py"])
    expected = prior_cpu.read(files["resume_receipt"])
    keys = set(expected) - {"training_seconds"}
    actual_model = out / "model.splat"
    actual_preview = out / "preview.json"
    check(set(data) == set(expected) and all(data[k] == expected[k] for k in keys) and
          math.isfinite(data["training_seconds"]) and 0 < data["training_seconds"] <= run["wall_seconds"] and
          data == prior_cpu.read(out / "receipt.json") and data["status"] == "PASS" and data["backend"] == cpu.BACKEND and
          digest(actual_model) == data["checkpoint_sha256"] == pins["endpoint"] and
          actual_model.read_bytes() == files["endpoint"].read_bytes() and
          digest(actual_preview) == data["preview_descriptor_sha256"] == pins["preview_descriptor"] and
          actual_preview.read_bytes() == files["preview_descriptor"].read_bytes(),
          "Installed corrected continuation diverged from the frozen native result")
    return dict(**run, result=data, receipt_sha256=digest(out / "receipt.json"), exact_checkpoint_bytes=True,
                exact_preview_descriptor=True, fields_matched_without_timing=len(keys))


def spill(directory, name, fd, out, reference):
    from PIL import Image
    pins, files = reference
    run, data = launch(directory, name, fd, cpu.RENDER, [*cpu.preview_argv(pins, files), "--out", out],
                       ["preview_checkpoint.py", "training/bounded_tiles_keyfix.py",
                        "training/keyfix_identity.py", "renderer/projected_metal.py"])
    png = out / "preview.png"
    with Image.open(png) as image:
        check(image.mode == "RGB" and image.size == (32, 16), "Unexpected spill output image")
        decoded = sha256(image.tobytes()).hexdigest()
    expected = prior_cpu.read(files["preview_receipt"])
    keys = set(expected) - {"render"}
    check(set(data) == set(expected) and all(data[k] == expected[k] for k in keys) and
          data == prior_cpu.read(out / "receipt.json") and data["status"] == "PASS" and data["renderer"] == cpu.RENDERER and
          data["render"]["device"] == expected["render"]["device"] == "Apple M4" and
          data["render"]["interactions"] == expected["render"]["interactions"] == 128 and
          data["frame_sha256"] == pins["preview_frame"] and digest(png) == pins["preview_png"] and
          png.read_bytes() == files["preview_png"].read_bytes() and decoded == pins["preview_rgb"],
          "Installed corrected spill preview diverged from the frozen native result")
    return dict(**run, result=data, receipt_sha256=digest(out / "receipt.json"), decoded_sha256=decoded,
                exact_png_bytes=True, fields_matched_without_render_diagnostics=len(keys))


def worker(args):
    fd = require_inherited_lease()
    job = json.loads(args.worker)
    check(job in jobs(STAGE) and prior_cpu.read(args.out.parent / "wheel_cache_manifest.json") ==
          prior_cpu.read(DOC / "wheels.json"), "Worker specification or dependency wheels differ")
    name = label(job)
    out = args.out.parent / (name + ".private")
    results = Path(os.environ["PHASE352_RESULTS"])
    cell, case = (resumed, "kitchen") if job["mode"] == "resumed" else (spill, "spill")
    try:
        result = cell(args.out.parent, name, fd, out, cpu.fixture(case, results))
    finally:
        sleep(4)
    write_report(args.out, dict(status="PASS", job=job, invariants=invariants(), runtime=metadata(),
                                dependency_inventory_sha=hash_inventory(inventory()), result=result,
                                output_checksums={k: result[k] for k in ("receipt_sha256", "stdout_sha256",
                                                                         "stderr_sha256", "origin_sha256")}))
    return 0


def summarize(rows, stage):
    results = {row["job"]["mode"]: row["result"] for row in indexed(rows, jobs(stage)).values()}
    check(len({r[k] for r in results.values() for k in ("cli_pid", "worker_pid")}) == 4 and
          all(r["lease_inherited"] and r["returncode"] == 0 for r in results.values()),
          "Expected distinct fresh installed CLI processes with their inherited GPU lease")
    return dict(rows=results, installed_wheel_sha256=WHEEL, exact_source_profile_sha256=PROFILE,
                exact_corrected_native_resume=True, exact_corrected_spill_preview=True,
                source_image_reads=0, dev_reads=0, final_reads=0)


def main():
    cli = parser()
    cli.add_argument("--wheel", type=Path)
    cli.add_argument("--results-dir", type=Path, default=cpu.RESULTS)
    args = cli.parse_args()
    if args.worker:
        return worker(args)
    check(args.wheel and digest(args.wheel) == WHEEL and args.attest_m4 and args.resume_from is None and
          args.stop_after is None, "Require the frozen wheel and a complete fresh M4 campaign")
    for case in package.profile()["cases"]:
        cpu.fixture(case, args.results_dir)
    with cpu.installed(args.wheel.resolve(strict=True)) as (work, installed):
        prior_cpu.exercise_observer(work)
        check(installed["distributions"] == prior_cpu.read(DOC / CPU_RECEIPT)["isolated_inventory"],
              "Offline installed dependency inventory differs")
        environment = {"PHASE344_WORK": str(work), "PHASE352_RESULTS": str(args.results_dir.resolve())}
        with (patch.dict(os.environ, environment), patch.object(admission, "CEILING", GPU_CEILING),
              patch.object(training_lease, "stable_gate", shared_admission)):
            return campaign(args, STAGE, Path(__file__).name, jobs, summarize, (
                *SOURCES, CONTRACT, "phase291_320/" + CPU_RECEIPT, "phase291_320/phase352_source_profile.json",
                "phase291_320/phase344_origin_probe.py", "phase291_320/phase344_source_profile.json",
                "phase291_320/wheels.json", "build_phase352_corrected_wheel.py",
                "audit_phase352_installed_corrected.py", "build_phase344_streamed_wheel.py",
                "audit_phase344_installed_workflow.py", "run_phase344_installed_v2.py",
                "audit_phase339_installed_workflow.py", "build_phase339_prepared_wheel.py",
                "run_phase229_training_install.py", "run_phase334_kitchen_final.py",
                "run_phase297_replay.py", "run_phase181_matched_capacity.py"))


if __name__ == "__main__":
    sys.exit(main())
