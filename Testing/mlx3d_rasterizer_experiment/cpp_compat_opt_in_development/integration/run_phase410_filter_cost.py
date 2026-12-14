"""Paired fixed-state filter cost under the same subgroup renderer in both arms."""

from hashlib import sha256
import json
import os
from pathlib import Path
from statistics import median
from time import sleep
from unittest.mock import patch

import phase140_gpu_lease as lease
import phase395_loss_pullback as paired
import run_phase407_subgroup_profile as guard
import run_phase409_fixed_filter as witness
from qualification_common import HERE, command, digest, invariants, inventory, metadata, write_report
from run_phase297_replay import check, resource

STAGES = {"kitchen": "410", "room": "411"}
CONTRACT = "phase291_320/PHASE410_411_FILTER_COST_CONTRACT.md"
SOURCES = tuple(dict.fromkeys((Path(__file__).name, CONTRACT, *witness.SOURCES, *paired.SOURCES)))
P409_SHA = "7eb7f8d90230ac02c394875e7fb084181083a985ca57a96b5a3774e42da4298c"
prior = guard.prior
frozen = paired.frozen


def approved_filter():
    check(len(P409_SHA) == 64, "A reviewed Phase 409 PASS pin is required")
    report, directory = paired.recovery.archived_supervisor("PHASE410_P409_REPORT", P409_SHA, "409", 1)
    expected, = witness.jobs("409")
    worker, = paired.recovery.authenticated_workers(report, directory, lambda job: job == expected)
    matrix = witness.summarize([worker], "409")
    check(matrix == report["matrix"] and matrix["exact_gate"] and matrix["disposition"] == "PASS" and
          report["lock_events"][-1]["event"] == "owner_closed" and
          all(digest(HERE / key) == value for key, value in report["manifest"]["scripts"].items()),
          "Fixed-filter witness, original sources or admission differs")
    return expected["candidate_sha256"], worker["checkpoint"]["report_sha"]


def binding(scene):
    candidate_sha, worker_sha = approved_filter()
    original, = (row for row in paired.jobs() if row["scene"] == scene)
    proof = guard.tiles.cpu_preflight()
    check(prior.GPU_CEILING == original["gpu_ceiling"] == 15 and
          original["control_source_sha256"] == witness.candidate.COMPACT_SHA and
          (frozen.WARM, frozen.SAMPLES, frozen.COST_LIMIT) == (2, 12, 0.98),
          "Unexpected control source, timing or admission")
    job = dict(original, stage=STAGES[scene], workload="fixed-filter-cost",
               candidate_source_sha256=candidate_sha, phase409_report_sha256=P409_SHA,
               phase409_worker_sha256=worker_sha, tile_source_sha256=proof["candidate_tile_sha256"],
               header_sha256=proof["exact_header_sha256"])
    return job, original


def execute(mx, original, directory):
    from mlx_gs.training import deterministic_shape as shape, deterministic_shape_keyfix as keyfix
    from phase291_320 import phase395_loss_candidate as slot

    check(keyfix._backward is shape._backward and shape._backward.__globals__ is vars(shape),
          "Corrected backward no longer resolves the shared kernel factory")
    factory = shape.backward_kernels
    stock = factory()
    tiles = guard.tiles.candidate_kernels(stock)
    check(tiles[0] is stock[0] and tiles[1] is not stock[1] and tiles[2] is stock[2],
          "Unexpected subgroup tile substitution")
    calls = reads = 0
    samples = []
    memory = frozen.memory

    def kernels():
        nonlocal calls
        calls += 1
        return tiles

    def outside_clock(device):
        nonlocal reads
        # The paired runner samples before and after every arm, outside the timer.
        if reads % 16 == 0 or reads % 56 == 55:
            samples.append(dict(allocator_read=reads, **guard.host_guard()))
        reads += 1
        return memory(device)

    with (patch.object(shape, "backward_kernels", kernels),
          patch.object(slot, "make_loss", witness.candidate.make_loss),
          patch.object(frozen, "memory", outside_clock)):
        result = paired.execute(mx, original, directory)
    timed_cases = sum(c["timing"] is not None for c in result["cases"])
    check(shape.backward_kernels is factory and reads == timed_cases * 56 and
          (not result["exact_gate"] or calls == 60) and mx.set_cache_limit(6 * 2**30) == 6 * 2**30,
          "Unexpected sample count, subgroup calls, cache or restoration")
    return dict(result, host_samples=samples, allocator_reads=reads, kernel_factory_calls=calls)


def worker(args):
    fd = lease.require_inherited_lease()
    job = json.loads(args.worker)
    try:
        expected, original = binding(job["scene"])
        check(job == expected, "Unexpected paired filter job")
        wheels = json.loads((args.out.parent / "wheel_cache_manifest.json").read_bytes())
        check(wheels == json.loads((HERE / prior.WHEELS).read_bytes()) and not wheels["missing"],
              "Paired filter dependencies differ")
        guard.host_guard()
        import mlx.core as mx

        mx.set_cache_limit(6 * 2**30)
        before = resource(mx)
        with mx.stream(mx.gpu):
            result = execute(mx, original, args.out.parent)
        result["worker_resources"] = [before, resource(mx)]
        check(lease.require_inherited_lease() == fd, "Paired filter worker lost the lease")
    finally:
        sleep(4)
    checksum = sha256(json.dumps(result, sort_keys=True, allow_nan=False).encode()).hexdigest()
    write_report(args.out, dict(status="PASS", job=job, invariants=invariants(), runtime=metadata(),
                               dependency_inventory_sha=prior.hash_inventory(inventory()), result=result,
                               output_checksums={"result": checksum}))
    return 0


def summarize(rows, matrix):
    worker_row, = prior.indexed(rows, matrix).values()
    result = worker_row["result"]
    cases = result["cases"]
    check([case["case"] for case in cases] == ["active", "ordinary"] and
          result["exact_gate"] == all(c["exact_gate"] for c in cases) and
          result["cost_gate"] == all(c["cost_gate"] for c in cases), "Incomplete filter coverage")
    for i, case in enumerate(cases):
        timing = case["timing"]
        if not case["exact_gate"]:
            check(timing is None and not case["cost_gate"], "Unexpected timing on a failed case")
            continue
        measured = timing["measured_pairs"]
        ratios = [r["observations"]["candidate"]["elapsed_ns"] /
                  r["observations"]["baseline"]["elapsed_ns"] for r in measured]
        check(len(timing["warm_pairs"]) == 2 and len(measured) == 12 and
              all(tuple(row["order"]) == (frozen.ROUTES if (j+i+matrix[0]["block"]) % 2 == 0
                                          else frozen.ROUTES[::-1])
                  for j, row in enumerate(timing["warm_pairs"] + measured)) and
              ratios == timing["paired_ratios"] and median(ratios) == timing["median_paired_ratio"] and
              timing["cost_gate"] == case["cost_gate"] == (median(ratios) <= 0.98),
              "Paired order, coverage or timing differs")
    return dict(result, disposition="PASS" if result["exact_gate"] and result["cost_gate"] else "REJECT")


def main():
    cli = prior.parser()
    cli.add_argument("--cpu-preflight", action="store_true")
    cli.add_argument("--scene", choices=STAGES)
    args = cli.parse_args()
    check(not os.path.lexists(args.out), "Require a fresh report path")
    if args.worker:
        return worker(args)
    check(args.scene in STAGES and args.resume_from is None and args.stop_after is None,
          "Require a fresh single-scene job")
    phase = STAGES[args.scene]
    matrix = [binding(args.scene)[0]]
    if args.cpu_preflight:
        write_report(args.out, dict(status="PASS", phase=phase, jobs=matrix, image_reads=0,
                                   source_sha256={name: digest(HERE / name) for name in SOURCES}))
        return 0
    rc, cpu, _ = command(["sysctl", "-n", "machdep.cpu.brand_string"], timeout=10)
    check(args.attest_m4 and rc == 0 and cpu.strip() == "Apple M4", "Verified Apple M4 host required")
    with (patch.object(lease, "LEGACY", guard.LEGACY), patch.object(lease, "legacy_pids", guard.campaign_legacy_pids),
          patch.object(prior.admission, "CEILING", prior.GPU_CEILING),
          patch.object(prior.training_lease, "stable_gate", guard.admission)):
        return prior.campaign(args, phase, Path(__file__).name, lambda stage: matrix,
                              lambda rows, stage: summarize(rows, matrix), SOURCES)


if __name__ == "__main__":
    raise SystemExit(main())
