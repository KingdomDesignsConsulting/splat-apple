"""Phase 423 synthetic adjoint screen on the qualified fixed forward."""

from hashlib import sha256
import json
import os
from pathlib import Path
import sys
from time import sleep
from unittest.mock import patch

import phase140_gpu_lease as lease
import phase412_gpu_admission as guard
import run_phase417_fixed_filter_profile as profile
from phase291_320 import phase423_filter_adjoint as candidate
from qualification_common import HERE, command, digest, invariants, inventory, metadata, write_report
from run_phase297_replay import check, resource

STAGE = "423"
CONTRACT = "phase291_320/PHASE423_FILTER_ADJOINT_CONTRACT.md"
CANDIDATE = "phase291_320/phase423_filter_adjoint.py"
SOURCES = tuple(dict.fromkeys((Path(__file__).name, CONTRACT, CANDIDATE, *profile.SOURCES)))
PINS = {
    "417": "48be5366270cd297237300dc06a07c3ad0ad35a700f8a7dc7cc4cf9d6c856042",
    "418": "e65db4eb9c221f433305f2e2f008f52d9434ba72c83e055b9bdc3817f0120bc8",
}
prior = profile.prior


def profile_focus(scene, phase):
    recovery = profile.recovery
    report, directory = recovery.archived_supervisor(f"PHASE423_P{phase}_REPORT", PINS[phase], phase, 1)
    row, = recovery.authenticated_workers(report, directory, lambda job: job["scene"] == scene)
    job = row["result"]["job"]
    result = profile.summarize([row], [job])
    ranks = result["rankings"]
    leader = ranks[0]["comparison_leader"]
    focus = (leader if all(r["routing_eligible"] and r["comparison_leader"] == leader for r in ranks)
             else "mixed-or-inconclusive")
    check(report["lock_events"][-1]["event"] == "owner_closed" and
          all(digest(HERE / name) == value for name, value in report["manifest"]["scripts"].items()) and
          report["matrix"] == result and result["candidate_source_sha256"] == candidate.FORWARD_SHA and
          job["filter_proof"] == candidate.forward.cpu_preflight() and
          [c["case"] for c in result["cases"]] == ["active", "ordinary"] and result["next_focus"] == focus,
          "Phase 417/418 source, closure, exactness or attribution differs")
    return focus


def jobs(stage):
    check(stage == STAGE and prior.GPU_CEILING == 15, "Unexpected phase or GPU policy")
    focus = {scene: profile_focus(scene, phase) for scene, phase in profile.STAGES.items()}
    check(focus["room"] == "loss_and_image_vjp", "Room did not qualify for loss attribution")
    return [dict(stage=stage, kind="synthetic", workload="filter-adjoint", mode="fma", seed=candidate.SEED,
                 density="3x2sizes", block=0, gpu_ceiling=15, profiles=PINS, focus=focus,
                 candidate_sha256=digest(HERE / CANDIDATE), proof=candidate.cpu_preflight())]


def worker(args):
    fd = lease.require_inherited_lease()
    job = json.loads(args.worker)
    try:
        check([job] == jobs(STAGE), "Unexpected filter witness job")
        wheels = json.loads((args.out.parent / "wheel_cache_manifest.json").read_bytes())
        check(wheels == json.loads((HERE / prior.WHEELS).read_bytes()) and not wheels["missing"],
              "Native filter dependencies differ")
        guard.host_guard()
        import mlx.core as mx

        mx.set_cache_limit(6 * 2**30)
        before = resource(mx)
        with mx.stream(mx.gpu):
            result = candidate.witness(mx)
        result["worker_resources"] = [before, resource(mx)]
        check(lease.require_inherited_lease() == fd and mx.set_cache_limit(6 * 2**30) == 6 * 2**30,
              "Filter witness lease or cache changed")
    finally:
        sleep(4)
    checksum = sha256(json.dumps(result, sort_keys=True, allow_nan=False).encode()).hexdigest()
    write_report(args.out, dict(status="PASS", job=job, invariants=invariants(), runtime=metadata(),
                               dependency_inventory_sha=prior.hash_inventory(inventory()), result=result,
                               output_checksums={"result": checksum}))
    return 0


def summarize(rows, stage):
    matrix = jobs(stage)
    worker_row, = prior.indexed(rows, matrix).values()
    result = worker_row["result"]
    cases = result["cases"]
    order = candidate.select(cases)
    check(result["proof"] == matrix[0]["proof"] and result["image_reads"] == 0 and
          result["exact_gate"] == (order is not None) and result["selected_order"] == order,
          "Adjoint order, proof or numerical disposition differs")
    return dict(result, disposition="PASS" if order is not None else "REJECT")


def main():
    cli = prior.parser()
    cli.add_argument("--cpu-preflight", action="store_true")
    args = cli.parse_args()
    check(not os.path.lexists(args.out), "Require a fresh report path")
    if args.worker:
        return worker(args)
    check(args.resume_from is None and args.stop_after is None, "Require a fresh filter witness")
    matrix = jobs(STAGE)
    if args.cpu_preflight:
        check("mlx.core" not in sys.modules, "MLX imported during CPU preflight")
        write_report(args.out, dict(status="PASS", phase=STAGE, jobs=matrix, image_reads=0,
                                   source_sha256={name: digest(HERE / name) for name in SOURCES}))
        return 0
    rc, cpu, _ = command(["sysctl", "-n", "machdep.cpu.brand_string"], timeout=10)
    check(args.attest_m4 and rc == 0 and cpu.strip() == "Apple M4", "Verified Apple M4 host required")
    with (patch.object(lease, "LEGACY", guard.LEGACY),
          patch.object(lease, "legacy_pids", guard.campaign_legacy_pids),
          patch.object(prior.admission, "CEILING", prior.GPU_CEILING),
          patch.object(prior.training_lease, "stable_gate", guard.admission)):
        return prior.campaign(args, STAGE, Path(__file__).name, jobs, summarize, SOURCES)


if __name__ == "__main__":
    raise SystemExit(main())
