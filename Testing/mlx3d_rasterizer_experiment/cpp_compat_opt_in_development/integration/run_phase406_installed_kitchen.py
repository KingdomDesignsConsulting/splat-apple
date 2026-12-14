"""One fresh installed Kitchen trajectory against authenticated Phase 393 controls."""

from hashlib import sha256
import json
import os
from pathlib import Path
import sys
from time import sleep
from unittest.mock import patch

import phase406_kitchen_controls as controls
import run_phase376_directional_full_budget as kitchen
import run_phase405_installed_subgroup_tiles as prior
from phase140_gpu_lease import require_inherited_lease
from phase147_evidence import indexed
from phase291_320.phase406_installed_tile_probe import HOST_STEPS
from qualification_common import HERE, command, digest, invariants, inventory, metadata, write_report
from run_phase140_143 import label
from run_phase297_replay import check

STAGE = "406"
WORKLOAD = "installed-kitchen-tiles"
P405_SHA = "fe543544f016656fcb96f71776dd2218212421b37b70dee8c5465c7cdbb2be2d"
PROBE = "phase406_installed_tile_probe"
PROBE_SOURCE = f"phase291_320/{PROBE}.py"
CONTRACT = "phase291_320/PHASE406_INSTALLED_KITCHEN_CONTRACT.md"
SOURCES = tuple(dict.fromkeys((Path(__file__).name, CONTRACT, PROBE_SOURCE, "phase406_kitchen_controls.py",
                              "run_phase405_installed_subgroup_tiles.py", *controls.SOURCES, *prior.SOURCES)))
supervisor = prior.supervisor
package = prior.package
read = prior.read


def jobs(stage):
    _, cpu, cpu_sha = prior.qualification()
    report, storage = prior.recovery.archived_supervisor("PHASE406_P405_REPORT", P405_SHA, "405", 2)
    workers = prior.recovery.authenticated_workers(report, storage, lambda job: job["workload"] == prior.WORKLOAD)
    matrix = report["matrix"]
    check(len(workers) == 2 and report["lock_events"][-1]["event"] == "owner_closed" and
          matrix["installed_wheel_sha256"] == cpu["wheel_sha256"] and
          all(matrix[key] for key in ("exact_restart", "native_tiles_proved", "exact_phase390_endpoint",
                                      "exact_phase390_png", "exact_phase390_ply")) and
          all(digest(HERE / name) == value for name, value in report["manifest"]["scripts"].items()),
          "Phase 405 installed workflow or source differs")
    descriptor, prepared, endpoint, _ = controls.references()
    check(stage == STAGE and kitchen.LIMIT == 600 and kitchen.GPU_CEILING == 15 and
          digest(descriptor) == controls.V4 and digest(prepared / "manifest.json") == controls.STORE and
          digest(endpoint / "model.splat") == controls.CHECKPOINT_SHA and read(descriptor)["seed"] == 20403,
          "Kitchen control or policy mismatch")
    return [dict(stage=stage, kind="real", workload=WORKLOAD, mode="installed-fresh", block=0, scene="kitchen",
                 density="4096x640x480", seed=20403, start=0, end=600, gpu_ceiling=15,
                 descriptor_sha256=controls.V4, prepared_sha256=controls.STORE, fixture_sha256=controls.FIXTURE_SHA,
                 endpoint_sha256=controls.CHECKPOINT_SHA, phase393_report_sha256=controls.P393_SHA,
                 wheel_sha256=cpu["wheel_sha256"], phase403_report_sha256=cpu["qualification"]["report_sha256"],
                 phase404_report_sha256=cpu_sha, phase405_report_sha256=P405_SHA,
                 probe_sha256=digest(HERE / PROBE_SOURCE), tile_sha256=package.TILE_SHA256)]


def execute(directory, job, fd):
    descriptor, prepared, _, _ = controls.references()
    name = label(job)
    out = directory / f"{name}.private"
    telemetry = directory / f"{name}.telemetry.json"
    site = prior.installed.site_packages(Path(os.environ["PHASE344_WORK"]))
    check(digest(site / f"{PROBE}.py") == job["probe_sha256"] and
          (site / f"{PROBE}.pth").read_text() == f"import {PROBE}\n", "Installed witness changed")
    runner = prior.installed.installed_v4
    with patch.object(kitchen, "V4", controls.V4), patch.object(runner, "package", package):
        args = [*kitchen.base_args(descriptor, prepared), "--steps", "600", "--preview-camera", kitchen.CAMERA,
                "--telemetry", telemetry, "--out", out]
        process, actual = runner.launch(directory, name, fd, package.ENTRY, args, prior.TRAIN_REQUIRED)
        receipt, _, _ = kitchen.read_training(out, read(descriptor), kitchen.checkpoint_identity(controls.V4),
                                               0, 600, None, process["wall_seconds"])
    proof_path = directory / f"{name}.tiles.json"
    proof, trace = read(proof_path), read(telemetry)
    origin = process["origin"]
    check(actual == receipt and "resume_sha256" not in actual and origin["main"] == package.ENTRY and
          origin["project_files"][package.SHADER_PATH] == package.source_inventory()[package.SHADER_PATH] and
          proof["pid"] == trace["pid"] == process["cli_pid"] and
          proof["verified_shaders"] == [[package.TILE_SHA256, package.HEADER_SHA256]] and
          proof["provisions"] == 1 and proof["mismatched_consumers"] == 0 and
          len(proof["backward_interactions"]) == len(trace["view_indices"]) == 600 and
          all(0 < value <= 2_000_000 for value in proof["backward_interactions"]) and
          [row["step"] for row in proof["allocator"]] == list(range(1, 601)) and
          tuple(row["step"] for row in proof["host"]) == HOST_STEPS == tuple(range(20, 601, 20)) and
          all(20 <= row["free_memory_pct"] <= 100 for row in proof["host"]) and
          all(row["active"] + row["cache"] <= 13 * 2**30 for row in
              [trace["allocator_before"], *proof["allocator"], trace["allocator_after"]]) and
          trace["cache_limit_bytes"] == trace["ending_cache_limit_bytes"] == 6 * 2**30 and
          trace["persistent_filter_bytes"] == 264 and trace["route"] == "loss-three" and
          (trace["start"], trace["end"]) == (0, 600) and trace["view_indices"] == receipt["view_indices"] and
          [row["step"] for row in trace["step_outputs"]] == [118, 119, 120, 121, 237, 238, 239, 240, 241],
          "Installed fresh start, dispatch evidence, telemetry or resource proof differs")
    comparison = controls.compare(out, trace)
    return dict(**process, comparison=comparison, checkpoint_sha256=receipt["checkpoint_sha256"],
                preview_descriptor_sha256=receipt["preview_descriptor_sha256"], edits=receipt["events"],
                receipt_sha256=digest(out / "receipt.json"), telemetry=trace, telemetry_sha256=digest(telemetry),
                native_tiles=proof, native_tiles_sha256=digest(proof_path), native_tiles_proved=True,
                exact_control=True, development_reads=0, final_reads=0)


def worker(args):
    fd = require_inherited_lease()
    directory, job = args.out.parent, json.loads(args.worker)
    try:
        wheels = read(directory / "wheel_cache_manifest.json")
        check([job] == jobs(STAGE) and wheels == read(HERE / supervisor.WHEELS) and not wheels["missing"],
              "Unexpected Phase 406 job or dependency inventory")
        result = execute(directory, job, fd)
        check(require_inherited_lease() == fd, "Phase 406 worker lost its inherited lease")
    finally:
        sleep(4)
    checksum = sha256(json.dumps(result, sort_keys=True, allow_nan=False).encode()).hexdigest()
    write_report(args.out, dict(status="PASS", job=job, invariants=invariants(), runtime=metadata(),
                               dependency_inventory_sha=prior.hash_inventory(inventory()), result=result,
                               output_checksums={"result": checksum}))
    return 0


def summarize(rows, stage):
    job, = jobs(stage)
    record, = indexed(rows, [job]).values()
    result = record["result"]
    check(record["job"] == job and result["returncode"] == 0 and result["lease_inherited"] and
          result["worker_pid"] != result["cli_pid"] and result["native_tiles_proved"] and
          result["exact_control"] and result["checkpoint_sha256"] == job["endpoint_sha256"],
          "Incomplete installed Kitchen qualification")
    return dict(installed_wheel_sha256=job["wheel_sha256"], entry=package.ENTRY, seed=job["seed"],
                start=0, end=600, native_tiles_proved=True, exact_phase393_endpoint=True, training=result)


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
          "Require a fresh guarded Phase 406 M4 campaign")
    jobs(STAGE)
    rc, cpu, _ = command(["sysctl", "-n", "machdep.cpu.brand_string"], timeout=10)
    check(rc == 0 and cpu.strip() == "Apple M4", "Verified Apple M4 host required")
    with (patch.object(prior, "PROBE", PROBE), patch.object(prior, "PROBE_SOURCE", PROBE_SOURCE),
          prior.installed_environment(), patch.object(supervisor.admission, "CEILING", kitchen.GPU_CEILING),
          patch.object(supervisor.training_lease, "stable_gate", prior.guarded_admission)):
        return supervisor.campaign(args, STAGE, Path(__file__).name, jobs, summarize, SOURCES)


if __name__ == "__main__":
    sys.exit(main())
