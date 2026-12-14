"""Qualify the private installed subgroup tiles on guarded Room continuation."""

from contextlib import contextmanager
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
from time import sleep
from unittest.mock import patch

import build_phase404_subgroup_tiles_wheel as package
from phase291_320.phase405_installed_tile_probe import HOST_STEPS, host_guard
from phase138_checkpoint import hash_inventory
from phase140_gpu_lease import require_inherited_lease
from phase147_evidence import indexed
import phase390_installed_compact_loss as earlier
from qualification_common import HERE, command, digest, invariants, inventory, metadata, write_report
from run_phase140_143 import label
import run_phase390_installed_compact_loss as supervisor
from run_phase297_replay import check


STAGE = "405"
WORKLOAD = "installed-subgroup-tiles"
P390_SHA = "e8b232db2778f33f5ab533740f08586bb534105c894ab1d83c3b906e08bcdceb"
P404_SHA = "4c41711554a3d5cf355a730a211e632c999ffe24ff84f8c0c95005c16985f7f1"
P404_WHEEL_SHA = "cf4e257150d466a115a1659933c133b69626db9b882065ea6d1f1151e71c2f90"
CONTRACT = "phase291_320/PHASE405_INSTALLED_SUBGROUP_TILES_CONTRACT.md"
PROBE = "phase405_installed_tile_probe"
PROBE_SOURCE = f"phase291_320/{PROBE}.py"
SOURCES = tuple(dict.fromkeys((CONTRACT, PROBE_SOURCE, "build_phase404_subgroup_tiles_wheel.py",
                              "audit_phase404_installed_subgroup_tiles.py", "phase291_320/phase404_subgroup_tiles_entry.py",
                              "run_phase390_installed_compact_loss.py", *supervisor.SOURCES)))
TRAIN_REQUIRED = (*earlier.TRAIN_REQUIRED, package.ENTRY_PATH, package.SHADER_PATH)
room = earlier.room
installed = earlier.installed_room
recovery = earlier.recovery
read = earlier.read


def qualification():
    cpu_path = Path(os.environ["PHASE405_P404_REPORT"]).resolve(strict=True)
    cpu_sha = digest(cpu_path)
    check(cpu_sha == os.environ["PHASE405_P404_REPORT_SHA256"] == P404_SHA,
           "Phase 404 CPU receipt fingerprint differs")
    cpu = read(cpu_path)
    prior_gate = package.eligibility(Path(os.environ["PHASE405_P403_REPORT"]), os.environ["PHASE405_P403_REPORT_SHA256"])
    wheel = Path(os.environ["PHASE405_WHEEL"]).resolve(strict=True)
    origin = cpu["verified_inventory"]
    validations = cpu["validations"]
    validation = validations["prepared_train_subgroup_tiles"]
    shader = cpu["installed_shader"]["receipt"]
    check(
        cpu["phase"] == 404 and cpu["status"] == "PASS" and cpu["native_execution"] is False and
        cpu["base_wheel_sha256"] == package.BASE_SHA256 and cpu["base_wheel_unchanged"] is True and
        cpu["qualification"] == prior_gate and cpu["reproducible_builds"] == 2 and cpu["inherited_modules"] == 32 and
        wheel.name == f"{package.PACKAGE}-{package.TAG}.whl" and digest(wheel) == cpu["wheel_sha256"] == P404_WHEEL_SHA and
        origin["files"] == package.source_inventory() and origin["version"] == package.VERSION and
        set(origin["requirements"]) == set(package.REQUIREMENTS) and
        set(validations) == {"prepared_train_streamed", "prepared_train_compact_loss", "prepared_train_subgroup_tiles"} and
        all(row["receipt"] == validation["receipt"] for row in validations.values()) and
        validation["receipt"]["status"] == "PASS" and validation["receipt"]["start_step"] == 119 and
        validation["origin"]["main"] == package.ENTRY and
        validation["origin"]["project_files"][package.ENTRY_PATH] == package.ENTRY_SHA256 and
        cpu["wrong_descriptor"]["refusal"] == "SHA-256 mismatch" and
        "requires its admitting parent and inherited GPU lease" == cpu["missing_lease"]["refusal"] and
        shader == dict(status="PASS", altered_payload_rejected=True, native_imports=0,
                       installed_kernel_wiring_verified=True, tile_sha256=package.TILE_SHA256,
                       header_sha256=package.HEADER_SHA256) and
        all(cpu[key] == 0 for key in ("source_image_reads", "dev_reads", "final_reads")),
        "Phase 404 reproducible wheel, isolated CPU parity, or shader proof differs",
    )
    return wheel, cpu, cpu_sha


def references():
    source = earlier.references()
    prefix, endpoint, expected, v4, _, preview, evidence = source
    report, storage = recovery.archived_supervisor("PHASE405_P390_REPORT", P390_SHA, "390", 2)
    resume, rendered = recovery.authenticated_workers(report, storage, lambda job: job["workload"] == earlier.WORKLOAD)
    a, b = (row["result"]["result"] for row in (resume, rendered))
    old_model = storage / f"{resume['name']}.private"
    old_png = storage / f"{rendered['name']}.private" / "preview.png"
    old_ply = storage / f"{rendered['name']}.ply.private" / "model.ply"
    old_trace = storage / f"{resume['name']}.telemetry.json"
    check(
        report["matrix"] == earlier.summarize([a, b]) and
        all(row["result"]["job"]["wheel_sha256"] == earlier.WHEEL for row in (resume, rendered)) and
        digest(prefix / "model.splat") == a["saved_prefix_sha256"] and
        digest(old_model / "model.splat") == a["checkpoint_sha256"] == evidence["checkpoint_sha256"] and
        (old_model / "model.splat").read_bytes() == (endpoint / "model.splat").read_bytes() ==
        (v4 / "model.splat").read_bytes() and
        digest(old_model / "preview.json") == a["preview_descriptor_sha256"] == b["preview_descriptor_sha256"] and
        (old_model / "preview.json").read_bytes() == (endpoint / "preview.json").read_bytes() and
        digest(old_model / "receipt.json") == a["receipt_sha256"] and
        digest(old_trace) == a["telemetry_sha256"] and read(old_trace) == a["telemetry"] and
        [event["step"] for event in a["edits"]] == [120, 240] and
        all(a["telemetry"][key] == expected["telemetry"][key] for key in
            ("view_indices", "active_steps", "pullback_steps", "step_outputs")) and
        digest(old_png) == digest(preview / "preview.png") == evidence["preview_png_sha256"] and
        digest(old_ply) == b["ply_export"]["receipt"]["ply_sha256"],
        "Retained Phase 390 Room resume, corrected preview, or CPU export differs",
    )

    p388, p388_storage = recovery.archived_supervisor("PHASE389_P388_REPORT", earlier.training.P388_SHA, "388", 3)
    full, = recovery.authenticated_workers(p388, p388_storage, lambda job: job["mode"] == "candidate-full")
    warm, native = earlier.projection.previous(p388_storage, full["result"]["job"])
    check(
        p388["matrix"]["exact_restart_gate"] and native["start"] == 0 and native["end"] == room.LIMIT and
        (warm / "model.splat").read_bytes() == (endpoint / "model.splat").read_bytes() and
        digest(warm / "preview.json") == expected["preview_descriptor_sha256"] and
        native["telemetry"]["view_indices"][recovery.SPLIT:] == a["telemetry"]["view_indices"] and
        native["telemetry"]["step_outputs"] == a["telemetry"]["step_outputs"],
        "Retained continuous compact-loss Room endpoint or exposures differ",
    )
    return source, (warm, old_model, old_png, old_ply, a, b)


def jobs(stage):
    _, cpu, cpu_sha = qualification()
    (prefix, _, expected, _, _, _, evidence), (_, _, _, _, ref, _) = references()
    _, _, spec = room.inputs()
    check(stage == STAGE and room.GPU_CEILING == 15, "Unexpected Room package stage or GPU ceiling")
    return [dict(stage=stage, kind="real", workload=WORKLOAD, mode=mode, block=block, scene="room",
                 density="4096x384x256", seed=spec["seed"], gpu_ceiling=room.GPU_CEILING,
                 descriptor_sha256=room.V4, prepared_sha256=room.STORE,
                 prefix_sha256=digest(prefix / "model.splat"), endpoint_sha256=evidence["checkpoint_sha256"],
                 telemetry_sha256=expected["telemetry_sha256"], wheel_sha256=cpu["wheel_sha256"],
                 phase403_report_sha256=cpu["qualification"]["report_sha256"], phase404_report_sha256=cpu_sha,
                 phase390_report_sha256=P390_SHA, phase390_resume_telemetry_sha256=ref["telemetry_sha256"],
                 observer_sha256=digest(HERE / installed.OBSERVER_SOURCE), probe_sha256=digest(HERE / PROBE_SOURCE),
                 tile_sha256=package.TILE_SHA256)
            for block, mode in enumerate(earlier.MODES)]


@contextmanager
def installed_environment():
    wheel, cpu, _ = qualification()
    installer = installed.cpu.earlier
    with patch.object(installer, "package", package), installer.installed(wheel) as (work, observed):
        installer.prior.exercise_observer(work)
        check(observed == cpu["verified_inventory"], "Isolated wheel inventory differs from Phase 404")
        site = installed.site_packages(work)
        for module, source in ((installed.OBSERVER, installed.OBSERVER_SOURCE), (PROBE, PROBE_SOURCE)):
            with (site / f"{module}.py").open("xb") as stream:
                stream.write((HERE / source).read_bytes())
        with (site / f"{PROBE}.pth").open("x") as stream:
            stream.write(f"import {PROBE}\n")
        with patch.dict(os.environ, {"PHASE344_WORK": str(work)}):
            yield


def resume(directory, name, fd, job, out, controls):
    reference, (warm, old_model, _, _, old, _) = controls
    site = installed.site_packages(Path(os.environ["PHASE344_WORK"]))
    check(digest(site / f"{PROBE}.py") == job["probe_sha256"] and
          (site / f"{PROBE}.pth").read_text() == f"import {PROBE}\n", "Installed witness changed before dispatch")
    with patch.object(earlier, "package", package), patch.object(earlier, "TRAIN_REQUIRED", TRAIN_REQUIRED):
        result = earlier.installed_resume(directory, name, fd, job, out, reference)
    proof_path = directory / f"{name}.tiles.json"
    proof = read(proof_path)
    trace, old_trace = result["telemetry"], old["telemetry"]
    observed = (out / "model.splat").read_bytes()
    total = room.LIMIT - recovery.SPLIT
    check(
        result["origin"]["main"] == package.ENTRY and result["origin"]["project_files"][package.SHADER_PATH] ==
        package.source_inventory()[package.SHADER_PATH] and proof["pid"] == result["cli_pid"] and
        proof["verified_shaders"] == [[package.TILE_SHA256, package.HEADER_SHA256]] and
        proof["provisions"] == 1 and proof["mismatched_consumers"] == 0 and
        len(proof["backward_interactions"]) == len(trace["view_indices"]) == total and
        all(0 < value <= 2_000_000 for value in proof["backward_interactions"]) and
        [row["step"] for row in proof["allocator"]] == list(range(recovery.SPLIT + 1, room.LIMIT + 1)) and
        tuple(row["step"] for row in proof["host"]) == HOST_STEPS and
        all(20 <= row["free_memory_pct"] <= 100 for row in proof["host"]) and
        all(row["active"] + row["cache"] <= 13 * 2**30 for row in proof["allocator"]) and
        all(trace[key] == old_trace[key] for key in ("view_indices", "active_steps", "pullback_steps", "step_outputs")) and
        result["edits"] == old["edits"] and [event["step"] for event in result["edits"]] == [120, 240] and
        observed == (old_model / "model.splat").read_bytes() == (warm / "model.splat").read_bytes() and
        (out / "preview.json").read_bytes() == (old_model / "preview.json").read_bytes(),
        "Installed Phase 404 tile dispatch, exact exposure trace, edit or endpoint differs",
    )
    return dict(result, native_tiles=proof, native_tiles_sha256=digest(proof_path),
                exact_installed_control=True, exact_continuous_compact_control=True)


def preview(directory, name, fd, job, out, controls, resume_job):
    reference, (_, _, old_png, old_ply, _, old) = controls
    model = earlier.previous_resume(directory, resume_job)
    with patch.object(installed.installed_v4, "package", package), patch.object(installed.cpu, "package", package):
        result = installed.corrected_preview(directory, name, fd, job, model, out, *reference[-2:])
    ply = directory / f"{name}.ply.private" / "model.ply"
    check(
        (out / "preview.png").read_bytes() == old_png.read_bytes() and ply.read_bytes() == old_ply.read_bytes() and
        result["ply_export"] == old["ply_export"] and
        result["frame_sha256"] == old["frame_sha256"] and result["decoded_rgb_sha256"] == old["decoded_rgb_sha256"] and
        package.ENTRY_PATH not in result["origin"]["project_files"] and
        package.SHADER_PATH not in result["origin"]["project_files"],
        "Installed corrected preview or exact five-field CPU PLY differs from Phase 390",
    )
    return dict(result, exact_installed_control_png=True, exact_installed_control_ply=True)


def worker(args):
    fd = require_inherited_lease()
    directory, job = args.out.parent, json.loads(args.worker)
    matrix = jobs(STAGE)
    wheels = read(directory / "wheel_cache_manifest.json")
    check(job in matrix and wheels == read(HERE / supervisor.WHEELS) and not wheels["missing"],
          "Unexpected Phase 405 job or dependency wheel inventory")
    name = label(job)
    out = directory / f"{name}.private"
    controls = references()
    try:
        if job["block"] == 0:
            result = resume(directory, name, fd, job, out, controls)
        else:
            result = preview(directory, name, fd, job, out, controls, matrix[0])
        check(require_inherited_lease() == fd, "Phase 405 worker lost its inherited lease")
    finally:
        sleep(4)
    checksum = sha256(json.dumps(result, sort_keys=True, allow_nan=False).encode()).hexdigest()
    write_report(args.out, dict(status="PASS", job=job, invariants=invariants(), runtime=metadata(),
                               dependency_inventory_sha=hash_inventory(inventory()), result=result,
                               output_checksums={"result": checksum}))
    return 0


def summarize(rows, stage):
    matrix = jobs(stage)
    records = sorted(indexed(rows, matrix).values(), key=lambda row: row["job"]["block"])
    training, render = [row["result"] for row in records]
    result = earlier.summarize([training, render])
    check(training["exact_installed_control"] and training["exact_continuous_compact_control"] and
          render["exact_installed_control_png"] and render["exact_installed_control_ply"],
          "Incomplete installed subgroup-tiles qualification")
    return dict(result, installed_wheel_sha256=matrix[0]["wheel_sha256"], cohort="Room resume 117 through 241",
                entry=package.ENTRY, native_tiles_proved=True, exact_phase390_endpoint=True,
                exact_phase390_png=True, exact_phase390_ply=True)


def guarded_admission(report, **options):
    gate = supervisor.shared_admission(report, **options)
    gate["host"] = host_guard()
    return gate


def main():
    cli = supervisor.parser()
    cli.add_argument("--cpu-preflight", action="store_true")
    args = cli.parse_args()
    check(not args.out.exists() and not args.out.is_symlink(), "Require a new private output path")
    if args.worker:
        return worker(args)
    if args.cpu_preflight:
        write_report(args.out, dict(status="PASS", phase=STAGE, jobs=jobs(STAGE), image_reads=0,
                                   source_sha256={name: digest(HERE / name) for name in SOURCES}))
        return 0
    check(args.attest_m4 and args.resume_from is None and args.stop_after is None,
          "Require a fresh guarded Phase 405 M4 campaign")
    jobs(STAGE)
    rc, cpu, _ = command(["sysctl", "-n", "machdep.cpu.brand_string"], timeout=10)
    check(rc == 0 and cpu.strip() == "Apple M4", "Verified Apple M4 host required")
    with (installed_environment(), patch.object(supervisor.admission, "CEILING", room.GPU_CEILING),
          patch.object(supervisor.training_lease, "stable_gate", guarded_admission)):
        return supervisor.campaign(args, STAGE, Path(__file__).name, jobs, summarize, SOURCES)


if __name__ == "__main__":
    sys.exit(main())
