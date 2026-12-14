"""Phase 424 Room and 425 Kitchen fixed-state paired input adjoint test."""

from hashlib import sha256
import json
import os
from pathlib import Path
import sys
from time import sleep
from unittest.mock import patch

import phase140_gpu_lease as lease
import phase412_gpu_admission as guard
import run_phase410_filter_cost as cost
import run_phase423_filter_adjoint as screen
from phase291_320 import phase387_loss_candidate as compact, phase409_fixed_filter as forward
from qualification_common import HERE, command, digest, invariants, inventory, metadata, write_report
from run_phase297_replay import check, resource

STAGES = {"room": "424", "kitchen": "425"}
CONTRACT = "phase291_320/PHASE424_425_ADJOINT_COST_CONTRACT.md"
SOURCES = tuple(dict.fromkeys((Path(__file__).name, CONTRACT, *screen.SOURCES, *cost.SOURCES)))
P423_SHA = "ca01a949cfcef1aa4b50d3db4af932b1ff55c8cf9d7728c0e9f7d048ed2178be"
prior = cost.prior
candidate = screen.candidate


def approved():
    check(len(P423_SHA) == 64, "Reviewed Phase 423 required")
    recovery = screen.profile.recovery
    report, directory = recovery.archived_supervisor("PHASE424_P423_REPORT", P423_SHA, "423", 1)
    expected, = screen.jobs("423")
    row, = recovery.authenticated_workers(report, directory, lambda job: job == expected)
    matrix = screen.summarize([row], "423")
    check(report["matrix"] == matrix and matrix["exact_gate"] and matrix["disposition"] == "PASS" and
          report["lock_events"][-1]["event"] == "owner_closed" and
          all(digest(HERE / name) == value for name, value in report["manifest"]["scripts"].items()),
          "Synthetic adjoint, guard or source proof differs")
    return matrix["selected_order"], row["checkpoint"]["report_sha"], expected["candidate_sha256"]


def binding(scene):
    order, worker_sha, source = approved()
    prior_job, original = cost.binding(scene)
    anchor = screen.profile.binding(scene)[0]
    check(all(prior_job[key] == anchor[key] for key in
              ("scene", "seed", "density", "slots", "cameras", "descriptor_sha256", "prepared_sha256",
               "checkpoint_sha256", "tile_source_sha256", "header_sha256", "candidate_source_sha256")) and
          prior_job["candidate_source_sha256"] == candidate.FORWARD_SHA,
          "Paired states, fixed forward or subgroup route changed")
    return dict(prior_job, stage=STAGES[scene], workload="adjoint-cost", order=order,
                phase423_worker_sha256=worker_sha, phase423_report_sha256=P423_SHA,
                control_source_sha256=candidate.FORWARD_SHA, candidate_source_sha256=source), original


def execute(mx, job, original, directory):
    order = job["order"]
    tiles = cost.guard.tiles
    original_tiles = tiles.candidate_kernels
    dispatch = dict(tiles=0, forward=[], adjoint=[])

    def provision(stock):
        factors, tile, reduce = original_tiles(stock)
        check(tile is not stock[1], "Stock tile kernel")

        def invoke(**kwargs):
            value = tile(**kwargs)
            count = kwargs["inputs"][4].size
            check(0 < count <= 2_000_000 and tuple(value[0].shape) == (count, 17), "Unexpected partial extent")
            dispatch["tiles"] += 1
            return value

        return factors, invoke, reduce

    def observe(kernel, kind):
        def materialize(extent, axis, *args):
            check(args == (() if kind == "forward" else (order,)), "Unexpected adjoint order")
            fn = kernel(extent, axis, *args)

            def invoke(**kwargs):
                result = fn(**kwargs)
                dispatch[kind].append(axis)
                return result

            return invoke

        return materialize

    def make_loss():
        return candidate.make_loss(order)

    # The Phase 410 engine resolves the control through the Phase 387 module
    # and the candidate through the Phase 409 module. Save the control first.
    check(cost.witness.candidate is forward, "Unexpected Phase 410 candidate binding")
    with (patch.object(compact, "make_loss", forward.make_loss), patch.object(forward, "make_loss", make_loss),
          patch.object(cost.guard, "host_guard", guard.host_guard),
          patch.object(tiles, "candidate_kernels", provision),
          patch.object(forward, "kernel", observe(forward.kernel, "forward")),
          patch.object(candidate, "kernel", observe(candidate.kernel, "adjoint"))):
        result = cost.execute(mx, original, directory)
    return dict(result, dispatch=dispatch, selected_order=order)


def worker(args):
    fd = lease.require_inherited_lease()
    job = json.loads(args.worker)
    try:
        expected, original = binding(job["scene"])
        check(job == expected, "Unexpected paired adjoint job")
        wheels = json.loads((args.out.parent / "wheel_cache_manifest.json").read_bytes())
        check(wheels == json.loads((HERE / prior.WHEELS).read_bytes()) and not wheels["missing"],
              "Paired adjoint dependencies differ")
        guard.host_guard()
        import mlx.core as mx

        mx.set_cache_limit(6 * 2**30)
        before = resource(mx)
        with mx.stream(mx.gpu):
            result = execute(mx, job, original, args.out.parent)
        result["worker_resources"] = [before, resource(mx)]
        check(lease.require_inherited_lease() == fd, "Paired adjoint worker lost the lease")
    finally:
        sleep(4)
    checksum = sha256(json.dumps(result, sort_keys=True, allow_nan=False).encode()).hexdigest()
    write_report(args.out, dict(status="PASS", job=job, invariants=invariants(), runtime=metadata(),
                               dependency_inventory_sha=prior.hash_inventory(inventory()), result=result,
                               output_checksums={"result": checksum}))
    return 0


def summarize(rows, matrix):
    result = cost.summarize(rows, matrix)
    if result["exact_gate"]:
        # Per route and state: one isolated VJP, one exact step, two warm
        # and twelve timed steps. Only candidate calls use the fixed adjoint.
        proof = result["dispatch"]
        check(result["selected_order"] == matrix[0]["order"] and
              proof["tiles"] == result["kernel_factory_calls"] == 60 and
              proof["forward"] == list(forward.AXES) * 64 and
              proof["adjoint"] == list(forward.AXES[::-1]) * 32,
              "Fixed forward, adjoint or subgroup dispatch differs")
    return result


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
        check("mlx.core" not in sys.modules, "CPU preflight imported MLX")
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
