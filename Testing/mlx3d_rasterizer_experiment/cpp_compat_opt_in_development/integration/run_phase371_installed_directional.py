"""Qualify the installed v4 branch, exact edit restart and corrected preview on M4."""
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import sys
from time import sleep
from unittest.mock import patch

import audit_phase371_installed_directional as cpu
import build_phase371_directional_wheel as package
import phase191_training_lease as training_lease
import run_phase181_matched_capacity as admission
import run_phase352_installed_corrected as earlier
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

STAGE = "371"
WHEEL = "87676e20a3e3a7a0ba9c65c10df8178c30ed7395e3558d6612f0910b0f47d8fb"
PROFILE = "fe1903d814d89309a6c872354f997a412f3e33be467ae46713efa6440a808fbd"
CPU = "0fda3eca58ad1b9bdbc4b4d7a7998e97187cf585531b3bacc296b16347f2e2b9"
CPU_NAME = "phase371_installed_cpu_receipt.json"
CONTRACT = "phase291_320/PHASE371_INSTALLED_DIRECTIONAL_CONTRACT.md"
TRAIN_REQUIRED = (*cpu.TRAIN_CPU, "training/deterministic_shape_directional.py",
                  "training/deterministic_shape_keyfix.py", "training/directional_mean.py",
                  "training/bounded_tiles_keyfix.py", "renderer/projected_metal.py")
PREVIEW_REQUIRED = (*cpu.PREVIEW_CPU, "training/bounded_tiles_keyfix.py", "renderer/projected_metal.py")
MODES = ("active-first-step", "resumed", "preview")


def jobs(stage):
    path = DOC / CPU_NAME
    evidence = cpu.prior.read(path)
    check(stage == STAGE and GPU_CEILING == 15 and digest(path) == CPU and digest(package.PROFILE) == PROFILE and
          evidence["status"] == "PASS" and evidence["wheel_sha256"] == WHEEL and
          evidence["source_inventory"] == package.source_inventory() and len(evidence["passed_tests"]) == 67 and
          evidence["probe_sha256"] == digest(cpu.prior.PROBE) and len(evidence["cross_identity_restore"]) == 6,
          "Pinned CPU evidence, dependency origin or admission policy changed")
    return [dict(stage=stage, kind="real", workload="installed-directional", density="4096x640x480", block=i,
                 mode=mode, seed=36901, gpu_ceiling=GPU_CEILING, wheel_sha256=WHEEL,
                 source_profile_sha256=PROFILE) for i, mode in enumerate(MODES)]


def fixture(private):
    frozen, outputs = cpu.reference()
    source = cpu.prior.read(DOC / CPU_NAME)["packing"]
    packed = private / "packed"
    check(source["receipt_sha256"] == frozen["pack_receipt_sha256"] and
          cpu.prior.read(packed / "receipt.json") == source["explicit"]["receipt"],
          "Literal installed packer output differs from its independent CPU qualification")
    descriptor, storage = cpu.prepared(packed, frozen, packed_receipt=source["receipt_sha256"])
    return frozen, outputs, descriptor, storage


def launch(directory, name, fd, module, argv, required):
    """Use the same isolated interpreter, import recording and lease as the earlier wheel."""
    with patch.object(earlier, "package", package):
        return earlier.launch(directory, name, fd, module, argv, required)


def train(directory, name, fd, mode, out, data):
    frozen, outputs, descriptor, storage = data
    active = mode == "active-first-step"
    pins = package.profile()["artifacts"]
    args = ["--descriptor", descriptor, "--descriptor-sha256", frozen["descriptor_sha256"], "--prepared", storage,
            "--steps", "1" if active else "2", "--preview-camera", "train-0049", "--out", out]
    if not active:
        args.extend(("--resume", outputs["before-edit"]["model"], "--resume-sha256", pins["before-edit"]["model"]))
    run, actual = launch(directory, name, fd, cpu.TRAIN, args, TRAIN_REQUIRED)
    reference = outputs["active-proof" if active else "resumed"]
    archived = cpu.prior.read(reference["receipt"])
    compared = set(archived) - {"training_seconds"}
    model, preview = out / "model.splat", out / "preview.json"
    check(set(actual) == set(archived) and all(actual[k] == archived[k] for k in compared) and
          actual == cpu.prior.read(out / "receipt.json") and math.isfinite(actual["training_seconds"]) and
          0 < actual["training_seconds"] <= run["wall_seconds"] and actual["version"] == 4 and
          actual["identity"] == frozen["identity"] and actual["preview_camera_id"] == "train-0049" and
          actual["checkpoint_sha256"] == digest(model) == digest(reference["model"]) and
          model.read_bytes() == reference["model"].read_bytes() and
          actual["preview_descriptor_sha256"] == digest(preview) and preview.read_bytes() == reference["preview"].read_bytes(),
          "Installed v4 checkpoint, preview descriptor or non-timing receipt differs")
    sys.path.insert(0, str(ROOT))
    from mlx_gs.training import practical_checkpoint as codec
    header, arrays = codec.load(model, frozen["identity"])
    if active:
        observed = cpu.prior.read(reference["active"])
        means = sha256(arrays["parameter_means"][713].tobytes()).hexdigest()
        moment = sha256(arrays["m_means"][713].tobytes()).hexdigest()
        check(header["steps"] == actual["step"] == 1 and actual["view_indices"] == [0] and
              observed["selected_rows"] == [713] and observed["selected_gradient_changed_vs_v3"] and
              means == observed["applied_selected_row_bits_sha256"] and
              moment == observed["selected_mean_moment_sha256"], "Installed first update did not bind the active mean proof")
        extra = dict(active_array_row=713, active_mean_sha256=means, active_mean_moment_sha256=moment,
                     matched_active_proof_sha256=digest(reference["active"]))
    else:
        expected, comparison = codec.load(outputs["reference"]["model"], frozen["identity"])
        check(header == expected and actual["start_step"] == 119 and header["steps"] == actual["step"] == 121 and
              actual["view_indices"] == [1, 0] and len(actual["events"]) == 1 and actual["events"][0]["step"] == 120 and
              len(arrays) == len(comparison) == 19 and arrays.keys() == comparison.keys() and
              all(value.tobytes() == comparison[k].tobytes() for k, value in arrays.items()) and
              model.read_bytes() == outputs["reference"]["model"].read_bytes(), "Installed v4 edit or endpoint recovery differs")
        extra = dict(exact_19_tensors=True, edit=actual["events"][0])
    return dict(**run, result=actual, receipt_sha256=digest(out / "receipt.json"), exact_checkpoint_bytes=True,
                fields_matched_without_timing=len(compared), **extra)


def resume_folder(directory):
    job = next(row for row in jobs(STAGE) if row["mode"] == "resumed")
    return directory / (label(job) + ".private")


def corrected_preview(directory, name, fd, out, data):
    from PIL import Image
    frozen, outputs, _, _ = data
    resumed = resume_folder(directory)
    descriptor, model = resumed / "preview.json", resumed / "model.splat"
    pins = package.profile()["artifacts"]
    check(digest(descriptor) == pins["resumed"]["preview"] and digest(model) == pins["resumed"]["model"],
          "Installed resumed checkpoint or preview descriptor differs")
    run, actual = launch(directory, name, fd, cpu.RENDER,
                         ["--descriptor", descriptor, "--descriptor-sha256", pins["resumed"]["preview"],
                          "--checkpoint", model, "--out", out], PREVIEW_REQUIRED)
    archived = cpu.prior.read(outputs["preview"]["receipt"])
    keys = set(archived) - {"render"}
    png = out / "preview.png"
    with Image.open(png) as image:
        check(image.mode == "RGB" and list(image.size) == frozen["size"], "Unexpected corrected installed RGB layout")
        decoded = sha256(image.tobytes()).hexdigest()
    check(set(actual) == set(archived) and all(actual[k] == archived[k] for k in keys) and
          actual == cpu.prior.read(out / "receipt.json") and actual["renderer"] == cpu.PREVIEW_RENDERER and
          actual["render"]["device"] == archived["render"]["device"] == "Apple M4" and
          actual["render"]["interactions"] == archived["render"]["interactions"] and
          digest(png) == pins["preview"]["png"] and png.read_bytes() == outputs["preview"]["png"].read_bytes() and
          decoded == pins["preview"]["decoded"], "Installed directional preview differs")
    return dict(**run, result=actual, receipt_sha256=digest(out / "receipt.json"),
                exact_png_bytes=True, decoded_sha256=decoded)


def worker(args):
    fd = require_inherited_lease()
    job = json.loads(args.worker)
    check(job in jobs(STAGE) and cpu.prior.read(args.out.parent / "wheel_cache_manifest.json") ==
          cpu.prior.read(DOC / "wheels.json"), "Unexpected directional wheel job or dependency inventory")
    directory, name, mode = args.out.parent, label(job), job["mode"]
    out = directory / (name + ".private")
    data = fixture(Path(os.environ["PHASE371_CPU_PRIVATE"]))
    try:
        result = corrected_preview(directory, name, fd, out, data) if mode == "preview" else train(directory, name, fd, mode, out, data)
    finally:
        sleep(4)
    write_report(args.out, dict(status="PASS", job=job, invariants=invariants(), runtime=metadata(),
                                dependency_inventory_sha=hash_inventory(inventory()), result=result,
                                output_checksums={k: result[k] for k in ("receipt_sha256", "stdout_sha256",
                                                                         "stderr_sha256", "origin_sha256")}))
    return 0


def summarize(rows, stage):
    results = {row["job"]["mode"]: row["result"] for row in indexed(rows, jobs(stage)).values()}
    check(len({r[k] for r in results.values() for k in ("worker_pid", "cli_pid")}) == 6 and
          all(r["lease_inherited"] and r["returncode"] == 0 for r in results.values()) and
          results["active-first-step"]["active_array_row"] == 713 and results["resumed"]["exact_19_tensors"] and
          results["preview"]["exact_png_bytes"], "Expected three serialized live installed v4 commands")
    return dict(rows=results, installed_wheel_sha256=WHEEL, source_profile_sha256=PROFILE,
                active_first_step_matched=True, exact_scheduled_edit_resume=True, exact_corrected_preview=True,
                source_photo_reads=0, development_reads=0, final_reads=0)


def main():
    cli = parser()
    cli.add_argument("--wheel", type=Path)
    cli.add_argument("--cpu-private", type=Path)
    args = cli.parse_args()
    if args.worker:
        return worker(args)
    check(args.wheel and digest(args.wheel) == WHEEL and args.cpu_private and args.attest_m4 and
          args.resume_from is None and args.stop_after is None, "Require the frozen wheel and full fresh M4 campaign")
    jobs(STAGE)
    fixture(args.cpu_private)
    with cpu.installed(args.wheel.resolve(strict=True)) as (work, installed):
        cpu.prior.exercise_observer(work)
        check(installed["distributions"] == cpu.prior.read(DOC / CPU_NAME)["installed_distributions"],
              "Installed dependency inventory differs")
        env = {"PHASE344_WORK": str(work), "PHASE371_CPU_PRIVATE": str(args.cpu_private.resolve())}
        with (patch.dict(os.environ, env), patch.object(admission, "CEILING", GPU_CEILING),
              patch.object(training_lease, "stable_gate", shared_admission)):
            return campaign(args, STAGE, Path(__file__).name, jobs, summarize, (
                *SOURCES, CONTRACT, "phase291_320/" + CPU_NAME, "phase291_320/phase371_source_profile.json",
                "phase291_320/phase369_directional_fixture_readback.json", "phase291_320/phase344_origin_probe.py",
                "phase291_320/wheels.json", "build_phase371_directional_wheel.py", "audit_phase371_installed_directional.py",
                "build_phase359_workflow_wheel.py", "audit_phase359_installed_workflow.py",
                "build_phase352_corrected_wheel.py", "audit_phase352_installed_corrected.py",
                "run_phase352_installed_corrected.py", "build_phase344_streamed_wheel.py",
                "audit_phase344_installed_workflow.py", "run_phase344_installed_v2.py",
                "audit_phase339_installed_workflow.py", "build_phase339_prepared_wheel.py",
                "run_phase229_training_install.py", "run_phase334_kitchen_final.py",
                "run_phase297_replay.py", "run_phase181_matched_capacity.py"))


if __name__ == "__main__":
    sys.exit(main())
