"""Fresh seed-20403 Kitchen run of the installed fixed-filter opt-in."""

from hashlib import sha256
import json
import os
from pathlib import Path
from time import sleep
from unittest.mock import patch

import phase140_gpu_lease as lease
import run_phase406_installed_kitchen as kitchen
import phase412_gpu_admission as guard
import run_phase415_installed_fixed_filter as room
from phase147_evidence import indexed
from qualification_common import HERE, command, digest, invariants, inventory, metadata, write_report
from run_phase297_replay import check

STAGE = "416"
WORKLOAD = "installed-kitchen-filter"
P406_SHA = "e67c7819e08c93a5bf2347f3eeb71223b0b1c0ffae3ffdf4e53b5e27fe2cb4da"
P415_SHA = "c8079c94d1378e8f5a63df88738e5ed34fb9d19776b95c0a292479fdd5f00a09"
PROBE = "phase416_installed_filter_probe"
PROBE_SOURCE = f"phase291_320/{PROBE}.py"
CONTRACT = "phase291_320/PHASE416_INSTALLED_KITCHEN_FILTER_CONTRACT.md"
SOURCES = tuple(dict.fromkeys((Path(__file__).name, CONTRACT, PROBE_SOURCE, "phase412_gpu_admission.py", *kitchen.SOURCES, *room.SOURCES)))
prior = room.prior
supervisor = room.supervisor


def archive(phase, sha, workload, count):
    report, directory = prior.recovery.archived_supervisor(f"PHASE416_P{phase}_REPORT", sha, phase, count)
    workers = prior.recovery.authenticated_workers(report, directory, lambda job: job["workload"] == workload)
    check(len(workers) == count and report["lock_events"][-1]["event"] == "owner_closed" and
          all(digest(HERE / key) == value for key, value in report["manifest"]["scripts"].items()),
          "Frozen installed worker, closure or source differs")
    return report["matrix"], directory, workers


def control():
    matrix, directory, rows = archive("406", P406_SHA, kitchen.WORKLOAD, 1)
    row, = rows
    name = row["name"]
    result = row["result"]["result"]
    model = directory / f"{name}.private"
    trace = directory / f"{name}.telemetry.json"
    check(matrix["training"] == result and matrix["exact_phase393_endpoint"] and
          matrix["installed_wheel_sha256"] == room.package.BASE_SHA256 and
          digest(model / "model.splat") == kitchen.controls.CHECKPOINT_SHA == result["checkpoint_sha256"] and
          digest(model / "receipt.json") == result["receipt_sha256"] and
          digest(model / "preview.json") == result["preview_descriptor_sha256"] and
          digest(trace) == result["telemetry_sha256"] and prior.read(trace) == result["telemetry"] and
          kitchen.controls.compare(model, result["telemetry"]) == result["comparison"],
          "Original Phase 406 installed Kitchen control differs")
    return row["result"]["job"], model, result


def jobs(stage):
    _, cpu, cpu_sha = room.qualification()
    matrix, _, rows = archive("415", P415_SHA, room.WORKLOAD, 2)
    original, _, _ = control()
    check(stage == STAGE and original["seed"] == 20403 and original["gpu_ceiling"] == 15 and
          matrix["native_filter_and_tiles_proved"] and matrix["exact_phase405"] and
          matrix["installed_wheel_sha256"] == cpu["wheel_sha256"] and
          matrix["resume"] == rows[0]["result"]["result"] and matrix["preview"] == rows[1]["result"]["result"],
          "Installed fixed filter witness differs")
    return [dict(original, stage=stage, workload=WORKLOAD, wheel_sha256=cpu["wheel_sha256"],
                 phase406_report_sha256=P406_SHA, phase414_report_sha256=cpu_sha, phase415_report_sha256=P415_SHA,
                 filter_proof=cpu["qualification"]["filter_proof"], probe_sha256=digest(HERE / PROBE_SOURCE))]


def overlay():
    return patch.multiple(prior, package=room.package, qualification=room.qualification, TRAIN_REQUIRED=room.TRAIN_REQUIRED,
                          PROBE=PROBE, PROBE_SOURCE=PROBE_SOURCE)


def worker(args):
    fd = lease.require_inherited_lease()
    directory, job = args.out.parent, json.loads(args.worker)
    try:
        wheels = prior.read(directory / "wheel_cache_manifest.json")
        check([job] == jobs(STAGE) and wheels == prior.read(HERE / supervisor.WHEELS) and not wheels["missing"],
              "Unexpected installed Kitchen job or dependencies")
        _, model, old = control()
        with overlay(), patch.multiple(kitchen, package=room.package, PROBE=PROBE):
            result = kitchen.execute(directory, job, fd)
        proof = result["native_tiles"]
        axes = ["horizontal", "vertical"]
        out = directory / f"{prior.label(job)}.private"
        check(proof["filter_sources"] == [[axis, job["filter_proof"]["shaders"]["480x640-" + axis]]
                                           for axis in axes] and
              proof["filter_axes"] == axes * 600 and proof["fixed_calls"] == 600 and
              all(result["telemetry"][key] == old["telemetry"][key] for key in
                  ("view_indices", "active_steps", "pullback_steps", "step_outputs")) and
              result["comparison"] == old["comparison"] and
              (out / "model.splat").read_bytes() == (model / "model.splat").read_bytes() and
              (out / "preview.json").read_bytes() == (model / "preview.json").read_bytes() and
              lease.require_inherited_lease() == fd, "Filter dispatch, reference parity or lease differs")
        result.update(exact_phase406=True, native_filter_proved=True)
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
          result["native_filter_proved"] and result["exact_phase406"] and result["exact_control"] and
          result["checkpoint_sha256"] == job["endpoint_sha256"], "Incomplete installed Kitchen evidence")
    return dict(installed_wheel_sha256=job["wheel_sha256"], entry=room.package.ENTRY, seed=job["seed"],
                start=0, end=600, native_filter_and_tiles_proved=True, exact_phase393_endpoint=True,
                exact_phase406=True, training=result)


def main():
    cli = supervisor.parser()
    cli.add_argument("--cpu-preflight", action="store_true")
    args = cli.parse_args()
    check(not os.path.lexists(args.out), "Require a new private output path")
    if args.worker:
        return worker(args)
    matrix = jobs(STAGE)
    if args.cpu_preflight:
        write_report(args.out, dict(status="PASS", phase=STAGE, jobs=matrix, image_reads=0,
                                   source_sha256={name: digest(HERE / name) for name in SOURCES}))
        return 0
    rc, cpu, _ = command(["sysctl", "-n", "machdep.cpu.brand_string"], timeout=10)
    check(args.attest_m4 and args.resume_from is None and args.stop_after is None and rc == 0 and cpu.strip() == "Apple M4",
          "Require a fresh guarded M4 campaign")
    with (overlay(), prior.installed_environment(), patch.object(lease, "LEGACY", guard.LEGACY),
          patch.object(lease, "legacy_pids", guard.campaign_legacy_pids),
          patch.object(supervisor.admission, "CEILING", supervisor.GPU_CEILING),
          patch.object(supervisor.training_lease, "stable_gate", guard.admission)):
        return supervisor.campaign(args, STAGE, Path(__file__).name, lambda stage: matrix, summarize, SOURCES)


if __name__ == "__main__":
    raise SystemExit(main())

