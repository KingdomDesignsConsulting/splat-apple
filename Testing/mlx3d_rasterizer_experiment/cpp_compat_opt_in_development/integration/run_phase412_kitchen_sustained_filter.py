"""Sustained Phase 409 filter comparison using the Phase 403 recovery protocol."""

from hashlib import sha256
import json
import os
from pathlib import Path
from time import sleep
from unittest.mock import patch

import phase140_gpu_lease as lease
import phase403_kitchen_sustained_tiles as prior
import run_phase403_kitchen_sustained_tiles as supervisor
import phase412_gpu_admission as guard
import run_phase410_filter_cost as screen
from phase291_320 import phase409_fixed_filter as fixed
from qualification_common import HERE, command, digest, invariants, inventory, metadata, write_report
from run_phase297_replay import check

STAGE = "412"
WORKLOAD = "kitchen-sustained-filter"
CONTRACT = "phase291_320/PHASE412_KITCHEN_SUSTAINED_FILTER_CONTRACT.md"
MODULE = prior.MODULE.rsplit(".", 1)[0] + ".phase412_observe_filter"
SOURCES = tuple(dict.fromkeys((Path(__file__).name, CONTRACT, "phase291_320/phase412_observe_filter.py",
                             "phase412_gpu_admission.py", "run_phase403_kitchen_sustained_tiles.py",
                             *supervisor.SOURCES, *screen.SOURCES)))
PINS = {"410": "8f4dbacda5b503c9c06800db36e50aca4f6ac4124149ed47c9dfba11c49d713a",
        "411": "630d0f055066f6d2bc5232924b3fdcd4825fbcb37aae46d73c81a915fcead1b2"}


def jobs(stage):
    check(stage == STAGE, "Invalid sustained phase")
    for scene, phase in screen.STAGES.items():
        report, folder = prior.recovery.archived_supervisor(f"PHASE412_P{phase}_REPORT", PINS[phase], phase, 1)
        row, = prior.recovery.authenticated_workers(report, folder, lambda j: j["scene"] == scene)
        job = row["result"]["job"]
        matrix = screen.summarize([row], [job])
        check(job["tile_source_sha256"] == prior.TILE_SHA and job["phase409_report_sha256"] == screen.P409_SHA and
              job["candidate_source_sha256"] == digest(Path(fixed.__file__)) and
              job["control_source_sha256"] == fixed.COMPACT_SHA and report["lock_events"][-1]["event"] == "owner_closed" and
              all(digest(HERE / key) == sha for key, sha in report["manifest"]["scripts"].items()) and
              matrix == report["matrix"] and matrix["disposition"] == "PASS" and matrix["kernel_factory_calls"] == 60,
              "Filter screen source, worker or eligibility differs")
    return [dict(job, stage=stage, workload=WORKLOAD, filter_proof=fixed.cpu_preflight(), filter_reports=PINS,
                 mode=job["mode"].replace("-tiles", "-fixed"), route="fixed" if job["route"] == "tiles" else job["route"])
            for job in prior.jobs(prior.STAGE)]


def verify_dispatch(trace, route, start, end):
    count = end - start
    calls = count if route == "fixed" else 0
    check(trace["route"] == route and trace["filter_proof"] == fixed.cpu_preflight() and
          trace["dispatch"] == dict(tile_calls=count, horizontal=calls, vertical=calls, provisions=1) and
          [r["step"] for r in trace["allocator"]] == list(range(start+1, end+1)) and
          all(0 <= r["active"] + r["cache"] <= 13 * 2**30 for r in trace["allocator"]) and
          [r["step"] for r in trace["host"]] == [start] + [i for i in range(start+1, end+1) if i % 20 == 0 or i == end] and
          all(r["free_memory_pct"] >= 20 and r["thermal"] and not r["legacy_workers"] for r in trace["host"]),
          "Incorrect dispatch counts, resource samples or filter source")


def worker(args):
    fd = lease.require_inherited_lease()
    job = json.loads(args.worker)
    try:
        matrix = jobs(STAGE)
        wheels = prior.read(args.out.parent / "wheel_cache_manifest.json")
        check(job in matrix and wheels == prior.read(HERE / supervisor.WHEELS) and not wheels["missing"],
              "Unexpected sustained worker or dependencies")
        # The original binding checks the historical stock tile. Both new arms use the subgroup tile.
        controls = prior.binding()
        with (patch.object(prior, "jobs", return_value=matrix), patch.object(prior, "binding", return_value=controls),
              patch.object(prior, "MODULE", MODULE), patch.object(prior, "BASE_TILE_SHA", prior.TILE_SHA)):
            result = prior.execute(args.out.parent, job, fd)
        if job["route"] != "preview":
            verify_dispatch(result["trace"], job["route"], job["start"], job["end"])
        check(lease.require_inherited_lease() == fd, "Sustained worker lost its lease")
    finally:
        sleep(4)
    checksum = sha256(json.dumps(result, sort_keys=True, allow_nan=False).encode()).hexdigest()
    write_report(args.out, dict(status="PASS", job=job, invariants=invariants(), runtime=metadata(),
                               dependency_inventory_sha=supervisor.hash_inventory(inventory()), result=result,
                               output_checksums={"result": checksum}))
    return 0


def summarize(results):
    check([r["route"] for r in results] == ["compact", "fixed", "fixed", "compact", "fixed", "preview"],
          "Unexpected sustained sequence")
    for row in results[:-1]:
        verify_dispatch(row["trace"], row["route"], row["start"], row["end"])
    # The Phase 403 gate names its candidate slot 'tiles'. Restore actual arm names in the published matrix.
    summary = prior.summarize([dict(r, route="tiles") if r["route"] == "fixed" else r for r in results])
    for pair in summary["pairs"]:
        pair["order"] = [r.replace("tiles", "fixed") for r in pair["order"]]
        times = pair["training_seconds"]
        times["fixed"] = times.pop("tiles")
    summary["arm_spreads"]["fixed"] = summary["arm_spreads"].pop("tiles")
    return dict(summary, workers=results, subgroup_both_arms=True)


def main():
    cli = supervisor.parser()
    cli.add_argument("--cpu-preflight", action="store_true")
    args = cli.parse_args()
    check(not os.path.lexists(args.out), "Require a fresh report path")
    if args.worker:
        return worker(args)
    matrix = jobs(STAGE)
    if args.cpu_preflight:
        write_report(args.out, dict(status="PASS", phase=STAGE, jobs=matrix,
                                   source_sha256={name: digest(HERE / name) for name in SOURCES}))
        return 0
    rc, cpu, _ = command(["sysctl", "-n", "machdep.cpu.brand_string"], timeout=10)
    check(args.attest_m4 and args.resume_from is None and args.stop_after is None and rc == 0 and cpu.strip() == "Apple M4",
          "Require a fresh M4 matrix")

    def aggregate(rows, stage):
        check(stage == STAGE, "Unexpected phase")
        entries = sorted(supervisor.indexed(rows, matrix).values(), key=lambda row: row["job"]["block"])
        return summarize([entry["result"] for entry in entries])

    with (patch.object(lease, "LEGACY", guard.LEGACY),
          patch.object(lease, "legacy_pids", guard.campaign_legacy_pids),
          patch.object(supervisor.admission, "CEILING", supervisor.GPU_CEILING),
          patch.object(supervisor.training_lease, "stable_gate", guard.admission)):
        return supervisor.campaign(args, STAGE, Path(__file__).name, lambda stage: matrix, aggregate, SOURCES)


if __name__ == "__main__":
    raise SystemExit(main())
