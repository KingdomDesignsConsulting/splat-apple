"""Qualify the private installed compact-loss entry on exact Room recovery."""
from contextlib import contextmanager
import os
from pathlib import Path
from unittest.mock import patch

import build_phase390_compact_loss_wheel as package
import phase383_cold_restart as projection
import phase385_installed_room as installed_room
import phase388_cold_restart as recovery
import phase389_paired_loss_training as training
import run_phase181_matched_capacity as admission
import run_phase380_directional_room_restart as room
from phase140_gpu_lease import require_inherited_lease
from qualification_common import HERE, digest
from run_phase140_143 import label
from run_phase297_replay import check
from run_phase337_prepared_process_restart import prior, read

STAGE = "390"
WORKLOAD = "installed-compact-loss"
WHEEL = "6fa7a8977aaa3ad05429035eaf1902ff03698c0e254061d59b1af71f1ec3b580"
MODES = ("installed-resume", "installed-preview")
TRAIN_REQUIRED = (*installed_room.installed_v4.TRAIN_REQUIRED, "prepared_train_compact_loss.py",
                  "training/compact_loss_experimental.py")
SOURCES = tuple(dict.fromkeys(("phase390_installed_compact_loss.py", "build_phase390_compact_loss_wheel.py",
                              "phase291_320/phase390_compact_loss_entry.py", "run_phase389_paired_loss_training.py",
                              *training.SOURCES, *installed_room.SOURCES)))


def wheel():
    path = Path(os.environ["PHASE390_WHEEL"]).resolve(strict=True)
    check(path.name == f"{package.PACKAGE}-{package.TAG}.whl" and digest(path) == WHEEL,
          "Frozen compact-loss distribution wheel differs")
    return path


def accepted_timing():
    expected_sha = os.environ["PHASE390_P389_REPORT_SHA256"]
    check(len(expected_sha) == 64 and all(ch in "0123456789abcdef" for ch in expected_sha),
          "Bind the Phase 389 supervisor report using its exact digest")
    report, directory = recovery.archived_supervisor("PHASE390_P389_REPORT", expected_sha, "389", 8)
    expected = training.jobs()
    workers = recovery.authenticated_workers(report, directory, lambda job: job["workload"] == training.WORKLOAD)
    check([row["result"]["job"] for row in workers] == expected and
          all(digest(HERE / source) == report["manifest"]["scripts"][source] for source in training.SOURCES),
          "Frozen Phase 389 sources, scene inputs or admitted order differ")
    verified = training.summarize([row["result"]["result"] for row in workers])
    check(verified == report["matrix"] and all(verified[key] for key in ("exact_gate", "jitter_gate", "cost_gate")),
          "The private installed smoke requires a passing exact and stable two-scene sustained cost gate")
    return expected_sha


def references():
    _, _, spec = room.inputs()
    baseline, baseline_proof = training.accepted_room(spec)
    report, directory = recovery.archived_supervisor("PHASE389_P388_REPORT", training.P388_SHA, "388", 3)
    workers = recovery.authenticated_workers(report, directory, lambda job: job["mode"] in
                                               {"candidate-prefix", "candidate-resume"})
    check(len(workers) == 2, "Missing retained compact-loss Room prefix or resume")
    prefix_job, resume_job = (row["result"]["job"] for row in workers)
    prefix, before = projection.previous(directory, prefix_job)
    endpoint, expected = projection.previous(directory, resume_job)
    header, arrays = room.codec.load(prefix / "model.splat", room.checkpoint_identity(room.V4))
    control_result = expected["retained_v4"]
    check(prefix_job["mode"] == "candidate-prefix" and resume_job["mode"] == "candidate-resume" and
          prefix_job["candidate_sha256"] == resume_job["candidate_sha256"] == recovery.CANDIDATE_SHA and
          (before["start"], before["end"], expected["start"], expected["end"]) == (0, recovery.SPLIT, recovery.SPLIT, room.LIMIT) and
          header["steps"] == recovery.SPLIT and len(arrays) == 19 and
          before["checkpoint_sha256"] == digest(prefix / "model.splat") == expected["resume_sha256"] and
          expected["checkpoint_sha256"] == digest(endpoint / "model.splat") == baseline_proof["checkpoint_sha256"] and
          expected["preview_descriptor_sha256"] == digest(endpoint / "preview.json") == baseline_proof["preview_descriptor_sha256"] and
          digest(endpoint / "receipt.json") == expected["receipt_sha256"] and
          control_result["checkpoint_sha256"] == expected["checkpoint_sha256"] and
          control_result["preview_frame_sha256"] == expected["preview_frame_sha256"],
          "Retained Phase 388 prefix or corrected endpoint differs from genuine v4")

    evidence = read(HERE / projection.P380_READBACK)
    reference = installed_room.local_path("PHASE385_PHASE380_REPORT",
                                          installed_room.RESULTS / "phase380-directional-room-restart-20261209-181617.json")
    historic = read(reference)
    png, preview = installed_room.archive_worker(reference, historic, "preview")
    check(digest(HERE / projection.P380_READBACK) == projection.P380_SHA and
          digest(reference) == evidence["supervisor_report_sha256"] and historic["phase"] == "380" and
          historic["status"] == "PASS" and historic["matrix"]["exact_recovery"] and
          digest(png / "receipt.json") == preview["receipt_sha256"] and
          digest(png / "preview.png") == preview["png_sha256"] == evidence["preview_png_sha256"] and
          expected["checkpoint_sha256"] == evidence["checkpoint_sha256"] and
          expected["preview_frame_sha256"] == evidence["internal_frame_sha256"], "Frozen literal corrected preview differs")
    return prefix, endpoint, expected, baseline, baseline_proof, png, evidence


def jobs():
    phase389_sha = accepted_timing()
    wheel()
    prefix, _, expected, _, _, _, evidence = references()
    _, _, spec = room.inputs()
    return [dict(stage=STAGE, kind="real", workload=WORKLOAD, mode=mode, block=block, scene="room",
                 density="4096x384x256", seed=spec["seed"], gpu_ceiling=room.GPU_CEILING,
                 descriptor_sha256=room.V4, prepared_sha256=room.STORE, prefix_sha256=digest(prefix / "model.splat"),
                 endpoint_sha256=evidence["checkpoint_sha256"], telemetry_sha256=expected["telemetry_sha256"],
                 wheel_sha256=WHEEL, phase389_report_sha256=phase389_sha, phase388_report_sha256=training.P388_SHA,
                 observer_sha256=digest(HERE / installed_room.OBSERVER_SOURCE)) for block, mode in enumerate(MODES)]


@contextmanager
def installed_environment():
    cpu = installed_room.cpu
    with patch.object(cpu.earlier, "package", package), cpu.earlier.installed(wheel()) as (work, inventory):
        cpu.prior.exercise_observer(work)
        original = read(cpu.DOC / installed_room.installed_v4.CPU_NAME)["installed_distributions"]
        expected = dict(original)
        check(expected.get(package.DIST) == package.base.VERSION, "Frozen base distribution inventory differs")
        expected[package.DIST] = package.VERSION
        check(inventory["distributions"] == expected, "Installed compact wheel dependencies differ")
        observer = installed_room.site_packages(work) / f"{installed_room.OBSERVER}.py"
        with observer.open("xb") as stream:
            stream.write((HERE / installed_room.OBSERVER_SOURCE).read_bytes())
        with patch.dict(os.environ, {"PHASE344_WORK": str(work)}):
            yield work


def installed_resume(directory, name, fd, job, out, reference):
    prefix, endpoint, expected, baseline, _, _, _ = reference
    descriptor, storage, spec = room.inputs()
    telemetry = directory / f"{name}.telemetry.json"
    arguments = [*room.base_args(descriptor, storage), "--steps", str(room.LIMIT - recovery.SPLIT),
                 "--preview-camera", room.CAMERA, "--resume", prefix / "model.splat",
                 "--resume-sha256", job["prefix_sha256"], "--out", out, "--telemetry", telemetry]
    runner = installed_room.installed_v4
    with patch.object(runner, "package", package):
        process, actual = runner.launch(directory, name, fd, package.ENTRY, arguments, TRAIN_REQUIRED)
    identity = room.checkpoint_identity(room.V4)
    receipt, header, arrays = room.read_training(out, spec, identity, recovery.SPLIT, room.LIMIT,
                                                 job["prefix_sha256"], process["wall_seconds"])
    archived = read(endpoint / "receipt.json")
    trace = read(telemetry)
    earlier = expected["telemetry"]
    controls = expected["retained_v4"]
    compare = {"compact_loss": training.same_state(endpoint, out, header, arrays, identity),
               "v4": training.same_state(baseline, out, header, arrays, identity)}
    windows = [row for row in trace["step_outputs"] if row["step"] in recovery.BASELINE_WINDOW]
    check(all(training.state_pass(comparison) for comparison in compare.values()) and
          set(actual) == set(archived) and actual == receipt and all(actual[key] == archived[key] for key in archived
                                                                    if key != "training_seconds") and
          receipt["checkpoint_sha256"] == job["endpoint_sha256"] and
          trace["pid"] == process["cli_pid"] and trace["route"] == recovery.ROUTE and
          (trace["start"], trace["end"]) == (recovery.SPLIT, room.LIMIT) and
          trace["cache_limit_bytes"] == trace["ending_cache_limit_bytes"] == 6 * 2**30 and
          trace["persistent_filter_bytes"] == 264 and all(trace[key]["active"] + trace[key]["cache"] <= 13 * 2**30
                                                         for key in ("allocator_before", "allocator_after")) and
          all(trace[key] == earlier[key] for key in ("view_indices", "active_steps", "pullback_steps", "step_outputs")) and
          windows == controls["step_outputs"] and all(activation in trace["active_steps"] for activation in
                                                        (recovery.EARLY_ACTIVATION, projection.ACTIVATION)),
          "Installed compact loss receipt, edited state, corrected preview or step evidence differs")
    return dict(**process, checkpoint_sha256=digest(out / "model.splat"),
                preview_descriptor_sha256=digest(out / "preview.json"), preview_frame_sha256=receipt["preview_frame_sha256"],
                receipt_sha256=digest(out / "receipt.json"), telemetry_sha256=digest(telemetry), telemetry=trace,
                comparisons=compare, edits=receipt["events"], exact_checkpoint_bytes=True, exact_19_tensors=True,
                exact_step_outputs=True, saved_prefix_sha256=job["prefix_sha256"])


def previous_resume(directory, job):
    name = label(job)
    manifest = read(directory / "manifest.json")
    with patch.object(admission, "CEILING", room.GPU_CEILING):
        current = admission.verify(directory, name, job, manifest)
        check(current is not None, "An admitted installed resume must precede the preview")
        marker, _ = current
        original = Path(marker["original"]).resolve(strict=True)
        check(admission.verify(original, name, job, manifest) == current, "Original installed resume receipt differs")
    out, result = prior(original, job)
    check(all(result[key] for key in ("exact_checkpoint_bytes", "exact_19_tensors", "exact_step_outputs")) and
          result["checkpoint_sha256"] == job["endpoint_sha256"] and
          digest(out / "preview.json") == result["preview_descriptor_sha256"], "Prior installed compact state differs")
    return out


def execute(directory, job, fd):
    matrix = jobs()
    check(job in matrix and require_inherited_lease() == fd, "Unexpected installed compact-loss worker")
    directory = Path(directory)
    name = label(job)
    out = directory / f"{name}.private"
    reference = references()
    if job["block"] == 0:
        result = installed_resume(directory, name, fd, job, out, reference)
    else:
        model = previous_resume(directory, matrix[0])
        with (patch.object(installed_room.installed_v4, "package", package),
              patch.object(installed_room.cpu, "package", package)):
            result = installed_room.corrected_preview(directory, name, fd, job, model, out, *reference[-2:])
    check(require_inherited_lease() == fd, "Installed compact-loss worker lost its lease")
    return result


def summarize(results):
    resume, preview = results
    check(len({row[key] for row in results for key in ("worker_pid", "cli_pid")}) == 4 and
          all(row["lease_inherited"] and row["returncode"] == 0 for row in results) and
          all(resume[key] for key in ("exact_checkpoint_bytes", "exact_19_tensors", "exact_step_outputs")) and
          resume["checkpoint_sha256"] == preview["checkpoint_sha256"] and
          resume["preview_frame_sha256"] == preview["frame_sha256"] and
          resume["preview_descriptor_sha256"] == preview["preview_descriptor_sha256"] and
          preview["exact_png_bytes"] and preview["ply_export"]["verified_vertex_parameters"] == 5,
          "Incomplete private installed compact-loss qualification")
    return dict(installed_wheel_sha256=WHEEL, exact_restart=True, exact_corrected_preview=True,
                exact_ply_parameter_fields=5, phase388_prefix_step=recovery.SPLIT, installed_endpoint_step=room.LIMIT,
                resume=resume, preview=preview, source_image_reads=0, dev_reads=0, final_reads=0)
