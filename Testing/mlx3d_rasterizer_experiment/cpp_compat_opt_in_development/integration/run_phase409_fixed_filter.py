"""Phase 409 synthetic exactness witness. No training or performance measurement."""

from hashlib import sha256
import json
import os
from pathlib import Path
from time import sleep
from unittest.mock import patch

import phase140_gpu_lease as lease
import run_phase407_subgroup_profile as profile
from phase291_320 import phase409_fixed_filter as candidate
from qualification_common import HERE, command, digest, invariants, inventory, metadata, write_report
from run_phase297_replay import check, resource

STAGE = "409"
CONTRACT = "phase291_320/PHASE409_FIXED_FILTER_CONTRACT.md"
CANDIDATE = "phase291_320/phase409_fixed_filter.py"
SOURCES = tuple(dict.fromkeys((Path(__file__).name, CONTRACT, CANDIDATE,
                              "../../../../mlx_gs/training/losses.py", *profile.SOURCES)))
PINS = {
    "407": "c8d3f2420c675e5de59d15bdf868e059ac70cbda29e0c06b68301ef3a46a8ed6",
    "408": "6ce0b198db7160f1c88f87375877116bcc766a78a689bf88b73ee085fcd242bf",
}
prior = profile.prior


def profile_focus(scene, phase):
    recovery = profile.compact.recovery
    report, directory = recovery.archived_supervisor(f"PHASE409_P{phase}_REPORT", PINS[phase], phase, 1)
    row, = recovery.authenticated_workers(report, directory, lambda job: job["scene"] == scene)
    result = row["result"]["result"]
    cases = result["cases"]
    ranks = [profile.compact.rank(case) for case in cases]
    leader = ranks[0]["comparison_leader"]
    focus = (leader if all(r["routing_eligible"] and r["comparison_leader"] == leader for r in ranks)
             else "mixed-or-inconclusive")
    check(report["lock_events"][-1]["event"] == "owner_closed" and
          all(digest(HERE / name) == value for name, value in report["manifest"]["scripts"].items()) and
          report["matrix"] == result and result["exact_gate"] and result["kernel_factory_calls"] == 42 and
          result["compact_loss_sha256"] == candidate.COMPACT_SHA and
          [c["case"] for c in cases] == ["active", "ordinary"] and
          result["rankings"] == ranks and result["next_focus"] == focus,
          "Phase 407/408 source, closure, exactness or attribution differs")
    return focus


def jobs(stage):
    check(stage == STAGE and prior.GPU_CEILING == 15 and all(len(h) == 64 for h in PINS.values()),
          "Require both reviewed profile pins and the shared GPU ceiling")
    focus = {scene: profile_focus(scene, phase) for scene, phase in profile.STAGES.items()}
    check("loss_and_image_vjp" in focus.values(), "Neither scene routes to loss")
    return [dict(stage=stage, kind="synthetic", workload="fixed-filter", mode="fma", seed=candidate.SEED,
                 density="5x2sizes", block=0, gpu_ceiling=15, profiles=PINS, focus=focus,
                 candidate_sha256=digest(HERE / CANDIDATE), proof=candidate.cpu_preflight())]


def worker(args):
    fd = lease.require_inherited_lease()
    job = json.loads(args.worker)
    try:
        check([job] == jobs(STAGE), "Unexpected filter witness job")
        wheels = json.loads((args.out.parent / "wheel_cache_manifest.json").read_bytes())
        check(wheels == json.loads((HERE / prior.WHEELS).read_bytes()) and not wheels["missing"],
              "Native filter dependencies differ")
        profile.host_guard()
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
    check(result["proof"] == matrix[0]["proof"] and result["image_reads"] == 0 and
          [(c["shape"], c["case"]) for c in cases] ==
          [(list(shape), case) for shape in candidate.SHAPES for case in candidate.CASES],
          "Filter witness coverage or source differs")
    for case in cases:
        axes = case["axes"]
        check([a["axis"] for a in axes] == list(candidate.AXES) and
              all(a["exact"] == (a["unequal_values"] == 0) == (a["stock_sha256"] == a["fixed_sha256"])
                  for a in axes) and case["exact"] == all(a["exact"] for a in axes),
              "Filter witness axis evidence differs")
    exact = all(c["exact"] for c in cases)
    check(result["exact_gate"] == exact, "Filter witness exact gate differs")
    return dict(result, disposition="PASS" if exact else "REJECT")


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
        write_report(args.out, dict(status="PASS", phase=STAGE, jobs=matrix, image_reads=0,
                                   source_sha256={name: digest(HERE / name) for name in SOURCES}))
        return 0
    rc, cpu, _ = command(["sysctl", "-n", "machdep.cpu.brand_string"], timeout=10)
    check(args.attest_m4 and rc == 0 and cpu.strip() == "Apple M4", "Verified Apple M4 host required")
    with (patch.object(lease, "LEGACY", profile.LEGACY),
          patch.object(lease, "legacy_pids", profile.campaign_legacy_pids),
          patch.object(prior.admission, "CEILING", prior.GPU_CEILING),
          patch.object(prior.training_lease, "stable_gate", profile.admission)):
        return prior.campaign(args, STAGE, Path(__file__).name, jobs, summarize, SOURCES)


if __name__ == "__main__":
    raise SystemExit(main())
