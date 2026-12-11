"""Smoke-test the frozen installed directional wheel on the Room restart."""

from contextlib import contextmanager
from hashlib import sha256
import os
from pathlib import Path
import sys
from unittest.mock import patch

import audit_phase371_installed_directional as cpu
import run_phase181_matched_capacity as admission
import run_phase371_installed_directional as installed_v4
from phase140_gpu_lease import require_inherited_lease
from phase383_cold_restart import ACTIVATION, P380_READBACK, P380_SHA, SPLIT, compare_state
from qualification_common import HERE, ROOT, digest
from run_phase140_143 import label
from run_phase297_replay import check
from run_phase337_prepared_process_restart import prior, read
from run_phase380_directional_room_restart import (
    CAMERA, FIXTURE, GPU_CEILING, LIMIT, STORE, V4, base_args, checkpoint_identity, inputs, read_training,
)

STAGE = "385"
RESULTS = ROOT/"results/phase291-320"
OBSERVER = "phase385_installed_room_child"
OBSERVER_SOURCE = f"phase291_320/{OBSERVER}.py"
WHEEL_NAME = f"{cpu.package.PACKAGE}-{cpu.package.TAG}.whl"
P383_REPORT_SHA = "a889d2db6d83c5fc9f45b0c70b6bcf5885855575fddf21c1285cc09ea983498f"
MODES = ("installed-resume", "installed-preview")
SOURCES = (
    "phase385_installed_room.py", OBSERVER_SOURCE, "phase383_cold_restart.py",
    "run_phase380_directional_room_restart.py", "run_phase371_installed_directional.py",
    "run_phase352_installed_corrected.py", "run_phase344_installed_v2.py",
    "audit_phase371_installed_directional.py", "audit_phase359_installed_workflow.py",
    "audit_phase344_installed_workflow.py", "audit_phase339_installed_workflow.py",
    "build_phase371_directional_wheel.py", "build_phase359_workflow_wheel.py",
    "build_phase352_corrected_wheel.py", "build_phase344_streamed_wheel.py",
    "build_phase339_prepared_wheel.py", "phase291_320/phase344_origin_probe.py",
    "phase291_320/phase371_source_profile.json", "phase291_320/phase371_installed_cpu_receipt.json",
    "phase291_320/wheels.json", FIXTURE, P380_READBACK,
    "../../../../mlx_gs/training/practical_checkpoint.py",
)


def local_path(variable, fallback):
    return Path(os.environ.get(variable, str(fallback))).resolve(strict=True)


def wheel():
    default = RESULTS/"phase371-offline-directional-20261209-175029"/WHEEL_NAME
    path = local_path("PHASE385_WHEEL", default)
    check(path.name == WHEEL_NAME and digest(path) == installed_v4.WHEEL, "Frozen installed v4 wheel differs")
    return path


def archive_worker(report_path, report, mode):
    directory = report_path.with_name(report_path.stem+"_artifacts")
    entry, = (row for row in report["workers"] if row["result"]["job"]["mode"] == mode)
    with patch.object(admission, "CEILING", GPU_CEILING):
        receipt = admission.verify(directory, entry["name"], entry["result"]["job"], report["manifest"])
    check(receipt == (entry["checkpoint"], entry["result"]), "Archived Room worker receipt differs")
    return directory/f"{entry['name']}.private", entry["result"]["result"]


def references():
    checkout = local_path("PHASE385_PHASE383_REPORT", RESULTS/"phase383-projection-20261211-081114.json")
    retained = local_path("PHASE385_PHASE380_REPORT", RESULTS/"phase380-directional-room-restart-20261209-181617.json")
    p380, p383 = read(retained), read(checkout)
    evidence = read(HERE/P380_READBACK)
    check(GPU_CEILING == 15 and digest(HERE/P380_READBACK) == P380_SHA and
          digest(retained) == evidence["supervisor_report_sha256"] and digest(checkout) == P383_REPORT_SHA and
          p380["phase"] == "380" and p383["phase"] == "383" and p380["status"] == p383["status"] == "PASS" and
          p383["matrix"]["recovery"]["exact_restart_gate"], "Native Room references differ")
    prefix, prefix_result = archive_worker(checkout, p383, "fork-prefix")
    endpoint, endpoint_result = archive_worker(checkout, p383, "fork-resume")
    _, baseline_result = archive_worker(checkout, p383, "v4-full")
    final_preview, preview_result = archive_worker(retained, p380, "preview")
    check(digest(prefix/"model.splat") == prefix_result["checkpoint_sha256"] == endpoint_result["resume_sha256"] and
          prefix_result["end"] == SPLIT and endpoint_result["start"] == SPLIT and
          endpoint_result["end"] == LIMIT and endpoint_result["view_indices"] == [134, 145, 143, 196] and
          digest(endpoint/"model.splat") == endpoint_result["checkpoint_sha256"] == evidence["checkpoint_sha256"] and
          digest(endpoint/"preview.json") == endpoint_result["preview_descriptor_sha256"] and
          digest(endpoint/"receipt.json") == endpoint_result["receipt_sha256"] and
          endpoint_result["preview_frame_sha256"] == evidence["internal_frame_sha256"] and
          digest(final_preview/"preview.png") == preview_result["png_sha256"] == evidence["preview_png_sha256"] and
          digest(final_preview/"receipt.json") == preview_result["receipt_sha256"] and
          endpoint_result["telemetry"]["active_steps"] == [ACTIVATION] and
          endpoint_result["telemetry"]["step_outputs"] == baseline_result["telemetry"]["step_outputs"],
          "Native Room prefix, output or activation differs")
    return prefix, endpoint, endpoint_result, final_preview, evidence


def jobs():
    installed_v4.jobs(installed_v4.STAGE)
    wheel()
    _, _, spec = inputs()
    prefix, _, _, _, evidence = references()
    return [dict(stage=STAGE, kind="real", workload="installed-room", density="4096x384x256",
                 mode=mode, block=block, seed=spec["seed"], gpu_ceiling=GPU_CEILING,
                 descriptor_sha256=V4, prepared_sha256=STORE, phase383_report_sha256=P383_REPORT_SHA,
                 prefix_sha256=digest(prefix/"model.splat"), endpoint_sha256=evidence["checkpoint_sha256"],
                 wheel_sha256=installed_v4.WHEEL, observer_sha256=digest(HERE/OBSERVER_SOURCE))
            for block, mode in enumerate(MODES)]


def site_packages(work):
    version = f"python{sys.version_info.major}.{sys.version_info.minor}"
    return work/"venv/lib"/version/"site-packages"


@contextmanager
def installed_environment():
    """Use the prior offline wheel installation and add only a test observer."""
    with cpu.installed(wheel()) as (work, inventory):
        cpu.prior.exercise_observer(work)
        check(inventory["distributions"] == read(cpu.DOC/installed_v4.CPU_NAME)["installed_distributions"],
              "Installed dependency inventory differs")
        observer = site_packages(work)/f"{OBSERVER}.py"
        with observer.open("xb") as stream:
            stream.write((HERE/OBSERVER_SOURCE).read_bytes())
        with patch.dict(os.environ, {"PHASE344_WORK": str(work)}):
            yield work


def observed_launch(directory, name, fd, job, mode, args, required):
    telemetry = directory/f"{name}.telemetry.json"
    work = Path(os.environ["PHASE344_WORK"]).resolve(strict=True)
    check(digest(site_packages(work)/f"{OBSERVER}.py") == job["observer_sha256"], "Installed observer differs")
    process, actual = installed_v4.launch(directory, name, fd, OBSERVER, [mode, telemetry, *args], required)
    trace = read(telemetry)
    check(trace["pid"] == process["cli_pid"] and trace["mode"] == mode and
          trace["cache_limit_bytes"] == trace["ending_cache_limit_bytes"] == 6*2**30 and
          all(trace[key]["active"] + trace[key]["cache"] <= 13*2**30
              for key in ("allocator_before", "allocator_after")),
          "Installed worker resource or subprocess proof differs")
    return dict(**process, telemetry=trace, telemetry_sha256=digest(telemetry)), actual


def observe_resume(directory, name, fd, job, out, reference):
    prefix, endpoint, expected, _, _ = reference
    descriptor, storage, spec = inputs()
    args = [*base_args(descriptor, storage), "--steps", str(LIMIT-SPLIT), "--preview-camera", CAMERA,
            "--resume", prefix/"model.splat", "--resume-sha256", job["prefix_sha256"], "--out", out]
    process, actual = observed_launch(
        directory, name, fd, job, "resume", args, installed_v4.TRAIN_REQUIRED,
    )
    rec, header, arrays = read_training(out, spec, checkpoint_identity(V4), SPLIT, LIMIT,
                                        job["prefix_sha256"], process["wall_seconds"])
    archived = read(endpoint/"receipt.json")
    compared = set(archived)-{"training_seconds"}
    state = compare_state(endpoint/"model.splat", out/"model.splat", header, arrays)
    trace = process["telemetry"]
    check(rec == actual and set(actual) == set(archived) and all(actual[k] == archived[k] for k in compared) and
          state["checkpoint"] and state["header"] and all(state["tensors"].values()) and
          (out/"preview.json").read_bytes() == (endpoint/"preview.json").read_bytes() and
          trace["pid"] == process["cli_pid"] and trace["active_steps"] == [ACTIVATION] and
          trace["pullback_steps"] == [ACTIVATION["step"]] and
          trace["step_outputs"] == expected["telemetry"]["step_outputs"],
          "Installed active Room continuation, edit or corrected descriptor differs")
    return dict(**process, checkpoint_sha256=rec["checkpoint_sha256"],
                preview_descriptor_sha256=rec["preview_descriptor_sha256"],
                receipt_sha256=digest(out/"receipt.json"), edit=rec["events"][0], exact_checkpoint_bytes=True,
                exact_19_tensors=True, exact_step_outputs=True)


def corrected_preview(directory, name, fd, job, model, out, retained, evidence):
    from PIL import Image

    descriptor, checkpoint = model/"preview.json", model/"model.splat"
    args = ["--descriptor", descriptor, "--descriptor-sha256", digest(descriptor), "--checkpoint", checkpoint]
    process, actual = observed_launch(
        directory, name, fd, job, "preview", [*args, "--out", out], installed_v4.PREVIEW_REQUIRED,
    )
    png = out/"preview.png"
    with Image.open(png, formats=("PNG",)) as image:
        check(image.mode == "RGB" and image.size == (384, 256), "Installed Room preview raster differs")
        decoded = sha256(image.tobytes()).hexdigest()
    archived = read(retained/"receipt.json")
    compared = set(archived)-{"render"}
    check(actual == read(out/"receipt.json") and set(actual) == set(archived) and
          all(actual[k] == archived[k] for k in compared) and
          actual["render"]["device"] == archived["render"]["device"] == "Apple M4" and
          actual["render"]["interactions"] == evidence["preview_interactions"] and
          digest(png) == archived["png_sha256"] == evidence["preview_png_sha256"] and
          png.read_bytes() == (retained/"preview.png").read_bytes() and
          decoded == evidence["preview_decoded_rgb_sha256"],
          "Installed corrected preview differs from Phase 380")
    work = Path(os.environ["PHASE344_WORK"]).resolve(strict=True)
    export_out = directory/f"{name}.ply.private"
    export_label = f"{name}.ply-export"
    with patch.object(cpu.earlier, "package", cpu.package):
        export = cpu.earlier.verify_export(work, export_out, descriptor, checkpoint, export_label)
    origin = directory/f"{export_label}.origin.json"
    with origin.open("xb") as stream:
        stream.write((work/f"{export_label}.origin.json").read_bytes())
    check(export["verified_vertex_parameters"] == 5 and export["verified_payload_bytes"] == 4096*68 and
          not cpu.CPU_FORBIDDEN.intersection(export["origin"]["project_files"]),
          "CPU PLY export leaked into native runtime or changed its payload")
    return dict(**process, receipt_sha256=digest(out/"receipt.json"), exact_png_bytes=True,
                decoded_rgb_sha256=decoded, frame_sha256=actual["frame_sha256"],
                preview_descriptor_sha256=actual["descriptor_sha256"], checkpoint_sha256=actual["checkpoint_sha256"],
                ply_export=export, ply_origin_sha256=digest(origin))


def previous_resume(directory):
    job = jobs()[0]
    name = label(job)
    manifest = read(directory/"manifest.json")
    with patch.object(admission, "CEILING", GPU_CEILING):
        current = admission.verify(directory, name, job, manifest)
        check(current is not None, "Installed Room restart is required before preview")
        marker, _ = current
        original = Path(marker["original"]).resolve(strict=True)
        check(admission.verify(original, name, job, manifest) == current,
              "Original installed Room restart receipt differs")
    out, result = prior(original, job)
    check(result["exact_checkpoint_bytes"] and result["exact_19_tensors"] and result["exact_step_outputs"],
          "Installed Room restart failed exactness")
    return out


def execute(directory, job, fd):
    check(job in jobs() and require_inherited_lease() == fd, "Unexpected installed Room job")
    name = label(job)
    out = directory/f"{name}.private"
    reference = references()
    if job["mode"] == MODES[0]:
        result = observe_resume(directory, name, fd, job, out, reference)
    else:
        result = corrected_preview(directory, name, fd, job, previous_resume(directory), out, *reference[-2:])
    check(require_inherited_lease() == fd, "Installed Room worker lost its lease")
    return result


def summarize(results):
    resume, preview = results
    check(len({row[key] for row in results for key in ("worker_pid", "cli_pid")}) == 4 and
          all(row["lease_inherited"] and row["returncode"] == 0 for row in results) and
          resume["checkpoint_sha256"] == preview["checkpoint_sha256"] and
          resume["preview_descriptor_sha256"] == preview["preview_descriptor_sha256"] and
          resume["exact_checkpoint_bytes"] and resume["exact_19_tensors"] and resume["exact_step_outputs"] and
          preview["exact_png_bytes"] and preview["ply_export"]["verified_vertex_parameters"] == 5,
          "Incomplete installed Room qualification")
    return dict(installed_wheel_sha256=installed_v4.WHEEL, phase383_prefix_route="experimental-projection-fork",
                phase383_prefix_step=SPLIT, installed_endpoint_step=LIMIT, exact_restart=True,
                exact_corrected_preview=True, exact_ply_parameter_fields=5, resume=resume, preview=preview,
                source_image_reads=0, dev_reads=0, final_reads=0)
