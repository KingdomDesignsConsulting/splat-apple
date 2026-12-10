"""Qualify pack-to-model-to-PNG-to-PLY through the consolidated installed workflow."""
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import sys
from time import sleep
from unittest.mock import patch

import audit_phase352_installed_corrected as earlier
import audit_phase359_installed_workflow as cpu
import build_phase359_workflow_wheel as package
import phase191_training_lease as training_lease
import run_phase181_matched_capacity as admission
import run_phase352_installed_corrected as earlier_native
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

STAGE = "359"
WHEEL = "64f68ed24df3d8abcda9e79d8b26eda187add88c341cfa8f8485b5a4f8453acf"
PROFILE = "8012722be3fa8cda539c4adfed5c3cddbf50003bb027bad0c4126a365b08955d"
CPU = "3ed70085f0c6c140d335449fbc1dee38280fb603910f66d3c17073960b070219"
PREVIEW_PUBLICATION = "7d62b16d1799ee3268d3f11111fb0ea0be3b1ed78c9048e631d0ec5d3d078c2a"
CONTRACT = "phase291_320/PHASE359_CONSOLIDATED_WORKFLOW_CONTRACT.md"
CPU_RECEIPT = "phase359_installed_cpu_receipt.json"
TRAIN_REQUIRED = ("prepared_train_streamed.py", "prepared_train.py", "preview_checkpoint.py",
                  "training/deterministic_shape_keyfix.py", "training/bounded_tiles_keyfix.py",
                  "training/keyfix_identity.py", "renderer/projected_metal.py")
PREVIEW_REQUIRED = ("preview_checkpoint.py", "training/bounded_tiles_keyfix.py",
                    "training/keyfix_identity.py", "renderer/projected_metal.py")
MODES = ("reference", "prefix", "resumed", "spill-preview")
EARLIER_TRAIN_RECEIPTS = {
    "reference": "e2f74964b5248d4899c307d9a66cd6cc7dbf7cda269b83139125aa6bb8c3e5a9",
    "prefix": "afc0972e9de06e11f31440902cc68166ad7caa33b84ccc9648f9ae124a381726",
}


def jobs(stage):
    receipt_path = DOC / CPU_RECEIPT
    data = cpu.prior.read(receipt_path)
    check(stage == STAGE and GPU_CEILING == 15 and digest(receipt_path) == CPU and digest(package.PROFILE) == PROFILE and
          digest(DOC / "phase356_preview_fix_readback.json") == PREVIEW_PUBLICATION and
          data["status"] == "PASS" and data["wheel_sha256"] == WHEEL and data["source_inventory"] == package.source_inventory() and
          len(data["passed_tests"]) == 66 and data["probe_sha256"] == digest(cpu.prior.PROBE),
          "Frozen CPU receipt, source identity, publisher or admission policy differs")
    return [dict(stage=stage, kind="synthetic", workload="installed-integrated", density="128x32x16", block=i,
                 mode=mode, seed=345, gpu_ceiling=GPU_CEILING, wheel_sha256=WHEEL,
                 source_profile_sha256=PROFILE) for i, mode in enumerate(MODES)]


def fixture(private):
    cpu_receipt = cpu.prior.read(DOC / CPU_RECEIPT)["cases"]["spill"]["packer"]
    pack = private / "packed-spill"
    proof, expected = earlier.fixture("spill")
    descriptor_path = pack / "descriptor.json"
    descriptor = cpu.prior.read(descriptor_path)
    storage = pack / "prepared"
    index = (storage / "target-index.bin").read_bytes()
    check(cpu.prior.read(pack / "receipt.json") == cpu_receipt["receipt"] and
          digest(pack / "receipt.json") == cpu_receipt["receipt_sha256"] and
          digest(descriptor_path) == proof["descriptor"] and digest(storage / "manifest.json") == proof["prepared"] and
          all((storage / key).read_bytes() == (expected["storage"] / key).read_bytes() for key in (
              "geometry.npz", "target-index.bin", "manifest.json")),
          "Installed authored spill fixture no longer matches its CPU proof")
    check(cpu.archive_inventory(storage, descriptor, index) ==
          cpu.archive_inventory(expected["storage"], descriptor, index), "Installed authored spill targets differ")
    return proof, expected, descriptor_path, storage


def output_path(directory, mode):
    job = next(job for job in jobs(STAGE) if job["mode"] == mode)
    return directory / (label(job) + ".private")


def launch(directory, name, fd, module, argv, required):
    with patch.object(earlier_native, "package", package):
        return earlier_native.launch(directory, name, fd, module, argv, required)


def train(directory, name, fd, mode, out, reference):
    pins, files, descriptor, storage = reference
    argv = ["--descriptor", descriptor, "--descriptor-sha256", pins["descriptor"], "--prepared", storage,
            "--steps", "2" if mode == "reference" else "1", "--preview-camera", "train-0000", "--out", out]
    if mode == "resumed":
        prefix = output_path(directory, "prefix") / "model.splat"
        check(digest(prefix) == pins["before"], "Actual installed paused model differs")
        argv += ["--resume", prefix, "--resume-sha256", pins["before"]]
    run, actual = launch(directory, name, fd, earlier.TRAIN, argv, TRAIN_REQUIRED)
    historical_name = {"reference": "0_reference", "prefix": "1_before-edit", "resumed": "2_resumed"}[mode]
    historical_path = files["endpoint"].parent.parent / ("synthetic_spill_128x32x16_" + historical_name + ".private")
    expected_path = historical_path / "receipt.json"
    check(digest(expected_path) == EARLIER_TRAIN_RECEIPTS.get(mode, pins["resume_receipt"]),
          "Archived synthetic training receipt differs from the Phase 345 supervisor")
    expected = cpu.prior.read(expected_path)
    keys = set(expected) - {"training_seconds"}
    model, preview = out / "model.splat", out / "preview.json"
    check(set(actual) == set(expected) and all(actual[k] == expected[k] for k in keys) and
          actual["status"] == "PASS" and actual["backend"] == earlier.BACKEND and
          actual == cpu.prior.read(out / "receipt.json") and 0 < actual["training_seconds"] <= run["wall_seconds"] and
          math.isfinite(actual["training_seconds"]) and
          digest(model) == actual["checkpoint_sha256"] == pins["before" if mode == "prefix" else "endpoint"] and
          model.read_bytes() == (historical_path / "model.splat").read_bytes() and
          digest(preview) == actual["preview_descriptor_sha256"] and
          preview.read_bytes() == (historical_path / "preview.json").read_bytes(),
          "Installed training bytes or exact synthetic progression differ")
    if mode == "resumed":
        uninterrupted = output_path(directory, "reference")
        check(model.read_bytes() == (uninterrupted / "model.splat").read_bytes() and
              preview.read_bytes() == (uninterrupted / "preview.json").read_bytes(),
              "Installed resumed checkpoint or descriptor diverged from the installed uninterrupted reference")
    return dict(**run, result=actual, receipt_sha256=digest(out / "receipt.json"),
                fields_matched_without_timing=len(keys), exact_checkpoint_bytes=True, exact_preview_descriptor=True)


def preview(directory, name, fd, out, reference):
    from PIL import Image
    pins, files, _, _ = reference
    resumed = output_path(directory, "resumed")
    spec, model = resumed / "preview.json", resumed / "model.splat"
    check(digest(spec) == pins["preview_descriptor"] and digest(model) == pins["endpoint"],
          "Actual installed resumed inputs differ")
    run, actual = launch(directory, name, fd, earlier.RENDER,
                         ["--descriptor", spec, "--descriptor-sha256", pins["preview_descriptor"],
                          "--checkpoint", model, "--out", out], PREVIEW_REQUIRED)
    expected = cpu.prior.read(files["preview_receipt"])
    keys = set(expected) - {"render"}
    with Image.open(out / "preview.png") as image:
        check(image.mode == "RGB" and image.size == (32, 16), "Unexpected installed corrected preview image")
        decoded = sha256(image.tobytes()).hexdigest()
    check(set(actual) == set(expected) and all(actual[k] == expected[k] for k in keys) and
          actual == cpu.prior.read(out / "receipt.json") and
          actual["render"]["device"] == expected["render"]["device"] == "Apple M4" and
          actual["render"]["interactions"] == expected["render"]["interactions"] == 128 and
          actual["frame_sha256"] == pins["preview_frame"] and decoded == pins["preview_rgb"] and
          digest(out / "preview.png") == pins["preview_png"] and
          (out / "preview.png").read_bytes() == files["preview_png"].read_bytes(),
          "Installed corrected spill preview differs from qualified oracle image")
    return dict(**run, result=actual, receipt_sha256=digest(out / "receipt.json"),
                decoded_sha256=decoded, exact_png_bytes=True)


def worker(args):
    fd = require_inherited_lease()
    job = json.loads(args.worker)
    check(job in jobs(STAGE) and cpu.prior.read(args.out.parent / "wheel_cache_manifest.json") ==
          cpu.prior.read(DOC / "wheels.json"), "Unexpected consolidated worker specification or wheels")
    directory, mode, name = args.out.parent, job["mode"], label(job)
    out = directory / (name + ".private")
    data = fixture(Path(os.environ["PHASE359_CPU_PRIVATE"]))
    try:
        result = preview(directory, name, fd, out, data) if mode == "spill-preview" else train(directory, name, fd, mode, out, data)
    finally:
        sleep(4)
    write_report(args.out, dict(status="PASS", job=job, invariants=invariants(), runtime=metadata(),
                                dependency_inventory_sha=hash_inventory(inventory()), result=result,
                                output_checksums={k: result[k] for k in ("receipt_sha256", "stdout_sha256",
                                                                         "stderr_sha256", "origin_sha256")}))
    return 0


def summarize(rows, stage):
    results = {row["job"]["mode"]: row["result"] for row in indexed(rows, jobs(stage)).values()}
    check(len({r[k] for r in results.values() for k in ("cli_pid", "worker_pid")}) == 8 and
          all(r["lease_inherited"] and r["returncode"] == 0 for r in results.values()) and
          results["reference"]["result"]["checkpoint_sha256"] == results["resumed"]["result"]["checkpoint_sha256"],
          "Expected four fresh serialized installed command processes and identical endpoints")
    return dict(rows=results, installed_wheel_sha256=WHEEL, source_profile_sha256=PROFILE,
                exact_cross_process_checkpoint=True, exact_corrected_preview=True,
                source_photo_reads=0, development_reads=0, final_reads=0)


def finalize_export(work, report):
    """Run a fifth, CPU-only command after the native supervisor releases its lease."""
    sys.path.insert(0, str(ROOT))
    raw = cpu.prior.read(report)
    check(raw["status"] == "PASS" and raw["executed_verified"] == 4 and
          raw["lock_events"][-1]["event"] == "owner_closed", "Incomplete native supervisor cannot finalize")
    directory = report.with_name(report.stem + "_artifacts")
    resumed = output_path(directory, "resumed")
    reference = output_path(directory, "reference")
    origin = cpu.verify_export(work, directory / "installed-ply", resumed / "preview.json", resumed / "model.splat",
                               "phase359-native-endpoint-export")
    rendered = raw["matrix"]["rows"]["spill-preview"]["result"]
    check((resumed / "model.splat").read_bytes() == (reference / "model.splat").read_bytes() and
          (resumed / "preview.json").read_bytes() == (reference / "preview.json").read_bytes() and
          origin["receipt"]["checkpoint_sha256"] == rendered["checkpoint_sha256"] and
          origin["receipt"]["descriptor_sha256"] == rendered["descriptor_sha256"],
          "Export failed to bind the exact rendered and independently trained endpoint")
    write_report(report.with_name(report.stem + "-export.json"),
                 dict(phase=359, status="PASS", raw_native_report_sha256=digest(report), cpu_export=origin,
                      exact_checkpoint_bytes=True, installed_wheel_sha256=WHEEL))


def main():
    cli = parser()
    cli.add_argument("--wheel", type=Path)
    cli.add_argument("--cpu-private", type=Path)
    args = cli.parse_args()
    if args.worker:
        return worker(args)
    check(args.wheel and args.cpu_private and digest(args.wheel) == WHEEL and args.attest_m4 and
          args.resume_from is None and args.stop_after is None, "Require frozen inputs and a complete fresh M4 campaign")
    jobs(STAGE)
    fixture(args.cpu_private)
    with cpu.installed(args.wheel.resolve(strict=True)) as (work, installed):
        cpu.prior.exercise_observer(work)
        check(installed["distributions"] == cpu.prior.read(DOC / CPU_RECEIPT)["installed_distributions"],
              "Consolidated offline installed dependency inventory differs")
        environment = {"PHASE344_WORK": str(work), "PHASE359_CPU_PRIVATE": str(args.cpu_private.resolve())}
        with (patch.dict(os.environ, environment), patch.object(admission, "CEILING", GPU_CEILING),
              patch.object(training_lease, "stable_gate", shared_admission)):
            code = campaign(args, STAGE, Path(__file__).name, jobs, summarize, (
                *SOURCES, CONTRACT, "phase291_320/" + CPU_RECEIPT, "phase291_320/phase359_source_profile.json",
                "phase291_320/phase344_origin_probe.py", "phase291_320/phase352_source_profile.json",
                "phase291_320/phase356_preview_fix_readback.json", "phase291_320/wheels.json",
                "build_phase359_workflow_wheel.py", "audit_phase359_installed_workflow.py",
                "build_phase352_corrected_wheel.py", "audit_phase352_installed_corrected.py",
                "run_phase352_installed_corrected.py", "build_phase344_streamed_wheel.py",
                "audit_phase344_installed_workflow.py", "run_phase344_installed_v2.py",
                "audit_phase339_installed_workflow.py", "build_phase339_prepared_wheel.py",
                "run_phase229_training_install.py", "run_phase334_kitchen_final.py",
                "run_phase297_replay.py", "run_phase181_matched_capacity.py"))
        if code == 0:
            finalize_export(work, args.out.resolve())
        return code


if __name__ == "__main__":
    sys.exit(main())
