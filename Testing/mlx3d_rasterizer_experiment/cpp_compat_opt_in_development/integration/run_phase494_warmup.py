"""Guarded single-worker Room warmup stability experiment with matched Phase 418 jobs."""

from hashlib import sha256
import json
import os
from pathlib import Path
import sys
from time import sleep
from unittest.mock import patch

import phase140_gpu_lease as lease
import phase412_gpu_admission as guard
import run_phase417_fixed_filter_profile as baseline
from phase291_320 import phase494_observer as observer
from qualification_common import HERE, command, digest, invariants, inventory, metadata, write_report
from run_phase297_replay import check, resource

prior = baseline.prior
WARM = {"A": 2, "B": 16}
SOURCES = (*baseline.SOURCES, Path(__file__).name, "phase291_320/phase494_observer.py",
           "test_phase494_observer.py", "phase291_320/PHASE493_RESULTS.md", "phase291_320/PHASE494_CONTRACT.md")
AUDIT = "77bdf7563670a5f52d00b9bdd3e0dfbb6705ecba6c6e9be444b100d50aae6b73"
CONTROL = "69e77b5a75b14b8e4b8140e41bc8013b46ad393d92be7fbbd908e872a5637641"


def binding(arm):
    root = Path(os.environ["PHASE384_P383_REPORT"]).resolve(strict=True).parent
    audit = root / "phase492-audit-20261214-191144.json"
    cpu = root / "phase492-20261214-190746-room-cpu.json"
    check(digest(audit) == AUDIT and digest(cpu) == CONTROL, "Phase 492 evidence changed")
    original = baseline.binding("room")[0]
    check(json.loads(cpu.read_bytes()) == dict(status="PASS", phase="418", jobs=[original], image_reads=0,
          source_sha256={name: digest(HERE / name) for name in baseline.SOURCES}),
          "Changed Room control or source")
    observer.prepare(WARM[arm])
    return dict(original, stage="494", workload="warmup-profile", arm=arm, warmup=WARM[arm],
                phase492_sha256=AUDIT), original


def worker(args):
    fd = lease.require_inherited_lease()
    job = json.loads(args.worker)
    try:
        expected, original = binding(job["arm"])
        check(job == expected, "Unexpected warmup job")
        wheels = json.loads((args.out.parent / "wheel_cache_manifest.json").read_bytes())
        check(wheels == json.loads((HERE / prior.WHEELS).read_bytes()) and not wheels["missing"],
              "Profile dependencies differ")
        guard.host_guard()
        import mlx.core as mx

        mx.set_cache_limit(6 * 2**30)
        before = resource(mx)
        with mx.stream(mx.gpu):
            result = observer.execute(mx, original, args.out.parent, job["warmup"])
        result["worker_resources"] = [before, resource(mx)]
        check(lease.require_inherited_lease() == fd, "Warmup worker lost the lease")
    finally:
        sleep(4)
    checksum = sha256(json.dumps(result, sort_keys=True, allow_nan=False).encode()).hexdigest()
    write_report(args.out, dict(status="PASS", job=job, invariants=invariants(), runtime=metadata(),
                               dependency_inventory_sha=prior.hash_inventory(inventory()), result=result,
                               output_checksums={"result": checksum}))
    return 0


def summarize(rows, matrix):
    row, = prior.indexed(rows, matrix).values()
    result = row["result"]
    warm = WARM[matrix[0]["arm"]]
    count = 40 + warm
    guards = sorted([*range(0, 2 * count, 14), 2 * count - 43, 2 * count - 1])
    check(row["job"] == matrix[0] and result["warmups"] == warm and result["exact_gate"]
          and result["kernel_factory_calls"] == result["dispatch"]["tile_calls"] == count
          and result["dispatch"]["filter_axes"] == list(baseline.fixed.AXES) * (count + 14)
          and result["dispatch"]["allocator_reads"] == 2 * count
          and [s["allocator_read"] for s in result["host_samples"]] == guards
          and [case["case"] for case in result["cases"]] == ["active", "ordinary"]
          and result["rankings"] == [baseline.subgroup.compact.rank(case) for case in result["cases"]],
          "Invalid warmup profile coverage or routing")
    for case in result["cases"]:
        for samples, n, kept in ((case["full_step_samples"], warm if case["case"] == "active" else 2, 12),
                                 (case["diagnostic_samples"], 2, 5)):
            check(len(samples) == n + kept and all(s["warmup"] is (i <= n) and
                  s["sample"] == (i if i <= n else i - n) for i, s in enumerate(samples, 1)),
                  "Invalid warmup or measured sequence")
    return result


def main():
    cli = prior.parser()
    cli.add_argument("--cpu-preflight", action="store_true")
    cli.add_argument("--arm", choices=WARM)
    args = cli.parse_args()
    check(not os.path.lexists(args.out), "Require a fresh report path")
    if args.worker:
        return worker(args)
    check(args.arm in WARM and args.resume_from is None and args.stop_after is None,
          "Require a fresh single-arm job")
    matrix = [binding(args.arm)[0]]
    proof = dict(status="PASS", phase="494", jobs=matrix, image_reads=0,
                 source_sha256={name: digest(HERE / name) for name in SOURCES})
    check("mlx.core" not in sys.modules, "CPU preflight imported MLX")
    if args.cpu_preflight:
        write_report(args.out, proof)
        return 0
    cpu = Path(os.environ["PHASE494_PREFLIGHT"]).resolve(strict=True)
    check(digest(cpu) == os.environ["PHASE494_PREFLIGHT_SHA"] and json.loads(cpu.read_bytes()) == proof,
          "Fresh arm differs from reviewed preflight")
    rc, host, _ = command(["sysctl", "-n", "machdep.cpu.brand_string"], timeout=10)
    check(args.attest_m4 and rc == 0 and host.strip() == "Apple M4", "Verified Apple M4 host required")
    with (patch.object(lease, "LEGACY", guard.LEGACY), patch.object(lease, "legacy_pids", guard.campaign_legacy_pids),
          patch.object(prior.admission, "CEILING", prior.GPU_CEILING),
          patch.object(prior.training_lease, "stable_gate", guard.admission)):
        return prior.campaign(args, "494", Path(__file__).name, lambda stage: matrix,
                              lambda rows, stage: summarize(rows, matrix), SOURCES)


if __name__ == "__main__":
    raise SystemExit(main())
