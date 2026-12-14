"""Qualify the installed fixed-filter entry against the original subgroup and compact Room controls."""

from hashlib import sha256
import json
import os
from pathlib import Path
from time import sleep
from unittest.mock import patch

import build_phase414_fixed_filter_wheel as package
import phase140_gpu_lease as lease
import run_phase405_installed_subgroup_tiles as prior
import phase412_gpu_admission as guard
import run_phase412_kitchen_sustained_filter as kitchen
import run_phase413_room_filter as room_filter
from qualification_common import HERE, command, digest, invariants, inventory, metadata, write_report
from run_phase297_replay import check

STAGE = "415"
WORKLOAD = "installed-fixed-filter"
P405_SHA = "fe543544f016656fcb96f71776dd2218212421b37b70dee8c5465c7cdbb2be2d"
P414_SHA = "ccd679cc20fa0a18a91df2fd8f7eacb788ce0ce02eecedd056fb8cfd587c5300"
WHEEL_SHA = "91bec1b0076ec5a4fa7b7c27f5f7a0534b8004f801e27be527f2b4ecd1f0be4c"
CONTRACT = "phase291_320/PHASE415_INSTALLED_FIXED_FILTER_CONTRACT.md"
PROBE = "phase415_installed_filter_probe"
PROBE_SOURCE = f"phase291_320/{PROBE}.py"
SOURCES = tuple(dict.fromkeys((Path(__file__).name, CONTRACT, PROBE_SOURCE, "phase412_gpu_admission.py", "run_phase413_room_filter.py",
                              "run_phase412_kitchen_sustained_filter.py", "run_phase405_installed_subgroup_tiles.py",
                              "build_phase414_fixed_filter_wheel.py", "audit_phase414_installed_fixed_filter.py",
                              "phase291_320/phase414_fixed_filter_entry.py",
                              *prior.SOURCES, *kitchen.SOURCES, *room_filter.SOURCES)))
TRAIN_REQUIRED = (*prior.TRAIN_REQUIRED, package.ENTRY_PATH, package.SHADER_PATH)
supervisor = prior.supervisor


def qualification():
    path = Path(os.environ["PHASE415_P414_REPORT"]).resolve(strict=True)
    wheel = Path(os.environ["PHASE415_WHEEL"]).resolve(strict=True)
    check(digest(path) == P414_SHA and digest(wheel) == WHEEL_SHA and
          wheel.name == f"{package.PACKAGE}-{package.TAG}.whl", "Require the reviewed Phase 414 wheel and audit")
    cpu = prior.read(path)
    gate = package.eligibility()
    inventory_ = cpu["verified_inventory"]
    validations = cpu["validations"]
    route = validations["prepared_train_fixed_filter"]
    shader = cpu["installed_shader"]["receipt"]
    check(cpu["status"] == "PASS" and cpu["phase"] == 414 and cpu["wheel_sha256"] == WHEEL_SHA and
          cpu["qualification"] == gate and cpu["reproducible_builds"] == 2 and cpu["inherited_modules"] == 34 and
          cpu["base_wheel_sha256"] == package.BASE_SHA256 and cpu["base_wheel_unchanged"] and
          inventory_["files"] == package.source_inventory() and inventory_["version"] == package.VERSION and
          set(inventory_["requirements"]) == set(package.REQUIREMENTS) and
          set(validations) == {"prepared_train_streamed", "prepared_train_compact_loss",
                               "prepared_train_subgroup_tiles", "prepared_train_fixed_filter"} and
          all(v["receipt"] == route["receipt"] for v in validations.values()) and
          route["receipt"]["training_views"] == 255 and route["receipt"]["start_step"] == 119 and
          route["origin"]["main"] == package.ENTRY and
          route["origin"]["project_files"][package.ENTRY_PATH] == package.ENTRY_SHA256 and
          cpu["wrong_descriptor"]["refusal"] == "SHA-256 mismatch" and
          cpu["unsupported_size"]["refusal"] == "Fixed filter requires 640x480 or 384x256" and
          cpu["missing_lease"]["refusal"] == "requires its admitting parent and inherited GPU lease" and
          shader["payload_sha256"] == package.GENERATED_PAYLOAD_SHA256 and
          shader["derived_sha256"] == gate["filter_proof"]["derived_sha256"] and
          shader["shaders"] == gate["filter_proof"]["shaders"] and shader["native_imports"] == 0 and
          all(shader[k] for k in ("altered_filter_rejected", "altered_tile_rejected", "altered_header_rejected",
                                  "installed_kernel_wiring_verified")) and not cpu["native_execution"] and
          cpu["source_image_reads"] == cpu["dev_reads"] == cpu["final_reads"] == 0,
          "Phase 414 installed eligibility differs")
    return wheel, cpu, P414_SHA


def controls():
    report, folder = prior.recovery.archived_supervisor("PHASE415_P405_REPORT", P405_SHA, "405", 2)
    rows = prior.recovery.authenticated_workers(report, folder, lambda job: job["workload"] == prior.WORKLOAD)
    train, preview = rows
    a, b = (r["result"]["result"] for r in rows)
    model = folder / f"{train['name']}.private"
    png = folder / f"{preview['name']}.private" / "preview.png"
    ply = folder / f"{preview['name']}.ply.private" / "model.ply"
    check(report["lock_events"][-1]["event"] == "owner_closed" and
          all(digest(HERE / name) == value for name, value in report["manifest"]["scripts"].items()) and
          report["matrix"]["resume"] == a and report["matrix"]["preview"] == b and
          report["matrix"]["native_tiles_proved"] and report["matrix"]["installed_wheel_sha256"] == package.BASE_SHA256 and
          digest(model / "model.splat") == a["checkpoint_sha256"] and
          digest(model / "preview.json") == a["preview_descriptor_sha256"] and
          digest(folder / f"{train['name']}.telemetry.json") == a["telemetry_sha256"] and
          digest(png.parent / "receipt.json") == b["receipt_sha256"] and
          digest(png) == prior.read(png.parent / "receipt.json")["png_sha256"] and digest(ply) == b["ply_export"]["receipt"]["ply_sha256"],
          "Installed subgroup Room control differs")
    return report["manifest"]["jobs"], model, png, ply, a


def jobs(stage):
    _, cpu, _ = qualification()
    original, model, _, _, _ = controls()
    reference, installed = prior.references()
    check(stage == STAGE and prior.room.GPU_CEILING == 15 and
          digest(reference[0] / "model.splat") == original[0]["prefix_sha256"] and
          (installed[1] / "model.splat").read_bytes() == (model / "model.splat").read_bytes(),
          "Installed subgroup and compact controls differ")
    return [dict(job, stage=stage, workload=WORKLOAD, probe_sha256=digest(HERE / PROBE_SOURCE),
                 phase405_report_sha256=P405_SHA, phase414_report_sha256=P414_SHA, wheel_sha256=WHEEL_SHA,
                 filter_proof=cpu["qualification"]["filter_proof"]) for job in original]


def overlay():
    return patch.multiple(prior, package=package, qualification=qualification, TRAIN_REQUIRED=TRAIN_REQUIRED,
                          PROBE=PROBE, PROBE_SOURCE=PROBE_SOURCE)


def worker(args):
    fd = lease.require_inherited_lease()
    directory, job = args.out.parent, json.loads(args.worker)
    try:
        matrix = jobs(STAGE)
        wheels = prior.read(directory / "wheel_cache_manifest.json")
        check(job in matrix and wheels == prior.read(HERE / supervisor.WHEELS) and not wheels["missing"],
              "Unexpected Phase 415 job or dependencies")
        name = prior.label(job)
        out = directory / f"{name}.private"
        reference = prior.references()
        _, model, png, ply, old = controls()
        # The launcher requires zero prior child RSS. Host checks run in the
        # admitting supervisor and the installed CLI observer.
        with overlay():
            if job["block"] == 0:
                result = prior.resume(directory, name, fd, job, out, reference)
                proof = result["native_tiles"]
                axes = ["horizontal", "vertical"]
                check(proof["filter_sources"] == [[axis, job["filter_proof"]["shaders"]["256x384-" + axis]]
                                                  for axis in axes] and
                      proof["filter_axes"] == axes * 124 and proof["fixed_calls"] == 124 and
                      all(result["telemetry"][k] == old["telemetry"][k] for k in
                          ("view_indices", "active_steps", "pullback_steps", "step_outputs")) and
                      (out / "model.splat").read_bytes() == (model / "model.splat").read_bytes() and
                      (out / "preview.json").read_bytes() == (model / "preview.json").read_bytes(),
                      "Installed fixed filter consumption, telemetry or exact endpoint differs")
                result["exact_phase405_endpoint"] = True
            else:
                result = prior.preview(directory, name, fd, job, out, reference, matrix[0])
                check((out / "preview.png").read_bytes() == png.read_bytes() and
                      (directory / f"{name}.ply.private" / "model.ply").read_bytes() == ply.read_bytes(),
                      "Installed preview or PLY differs from Phase 405")
                result["exact_phase405_export"] = True
        check(lease.require_inherited_lease() == fd, "Phase 415 worker lost its inherited lease")
    finally:
        sleep(4)
    checksum = sha256(json.dumps(result, sort_keys=True, allow_nan=False).encode()).hexdigest()
    write_report(args.out, dict(status="PASS", job=job, invariants=invariants(), runtime=metadata(),
                               dependency_inventory_sha=prior.hash_inventory(inventory()), result=result,
                               output_checksums={"result": checksum}))
    return 0


def summarize(rows, stage):
    matrix = jobs(stage)
    records = sorted(prior.indexed(rows, matrix).values(), key=lambda row: row["job"]["block"])
    training, render = [row["result"] for row in records]
    result = prior.earlier.summarize([training, render])
    check(training["exact_phase405_endpoint"] and render["exact_phase405_export"] and
          training["native_tiles"]["fixed_calls"] == 124,
          "Incomplete fixed filter training or output evidence")
    return dict(result, installed_wheel_sha256=WHEEL_SHA, entry=package.ENTRY,
                native_filter_and_tiles_proved=True, exact_phase405=True)


def main():
    cli = supervisor.parser()
    cli.add_argument("--cpu-preflight", action="store_true")
    args = cli.parse_args()
    check(not os.path.lexists(args.out), "Require a fresh private output path")
    if args.worker:
        return worker(args)
    matrix = jobs(STAGE)
    if args.cpu_preflight:
        write_report(args.out, dict(status="PASS", phase=STAGE, jobs=matrix, image_reads=0,
                                   source_sha256={name: digest(HERE / name) for name in SOURCES}))
        return 0
    rc, cpu, _ = command(["sysctl", "-n", "machdep.cpu.brand_string"], timeout=10)
    check(args.attest_m4 and args.resume_from is None and args.stop_after is None and
          rc == 0 and cpu.strip() == "Apple M4", "Require a fresh guarded M4 campaign")
    with (overlay(), prior.installed_environment(), patch.object(lease, "LEGACY", guard.LEGACY),
          patch.object(lease, "legacy_pids", guard.campaign_legacy_pids),
          patch.object(supervisor.admission, "CEILING", prior.room.GPU_CEILING),
          patch.object(supervisor.training_lease, "stable_gate", guard.admission)):
        return supervisor.campaign(args, STAGE, Path(__file__).name, lambda stage: matrix, summarize, SOURCES)


if __name__ == "__main__":
    raise SystemExit(main())
