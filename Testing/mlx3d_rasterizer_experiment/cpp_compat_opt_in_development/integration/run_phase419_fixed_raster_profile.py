"""Phase 419 Kitchen raster backward attribution on the authenticated Phase 417 route."""

from hashlib import sha256
import json
import os
from pathlib import Path
import sys
from time import sleep
from unittest.mock import patch

import phase140_gpu_lease as lease
import phase399_raster_backward_profile as split
import phase412_gpu_admission as guard
import run_phase417_fixed_filter_profile as baseline
from phase291_320 import phase409_fixed_filter as fixed
from qualification_common import HERE, command, digest, invariants, inventory, metadata, write_report
from run_phase297_replay import check, resource

prior = baseline.prior
STAGES = {"kitchen": "419"}
CONTRACT = "phase291_320/PHASE419_FIXED_RASTER_PROFILE_CONTRACT.md"
SOURCES = tuple(dict.fromkeys((Path(__file__).name, CONTRACT, *baseline.SOURCES, *split.SOURCES)))
P417_SHA = "48be5366270cd297237300dc06a07c3ad0ad35a700f8a7dc7cc4cf9d6c856042"


def binding(scene="kitchen"):
    from mlx_gs.training import practical_checkpoint as codec
    from mlx_gs.training.directional_identity import checkpoint_identity

    check(scene == "kitchen", "Only Kitchen qualified for raster backward attribution")
    original = baseline.binding(scene)[0]
    folder = Path(os.environ["PHASE384_P383_REPORT"]).resolve(strict=True).parent
    with patch.dict(os.environ, PHASE419_P417_REPORT=str(folder / "phase417-kitchen-20261214-090904.json")):
        report, directory = baseline.recovery.archived_supervisor("PHASE419_P417_REPORT", P417_SHA, "417", 1)
    worker, = baseline.recovery.authenticated_workers(report, directory, lambda job: job == original)
    anchor = baseline.summarize([worker], [original])
    check(report["matrix"] == anchor and report["lock_events"][-1]["event"] == "owner_closed" and
          all(digest(HERE / key) == value for key, value in report["manifest"]["scripts"].items()) and
          anchor["next_focus"] == "raster_backward" and len(anchor["cases"]) == 2 and
          all(row["comparison_leader"] == "raster_backward" and row["routing_eligible"]
              for row in anchor["rankings"]), "Phase 417 routing, sources or admission differ")
    identity = checkpoint_identity(original["descriptor_sha256"])
    retained = directory / "profile-kitchen.private"
    for row in anchor["cases"]:
        case = row["case"]
        paths = {"baseline": retained / f"{case}-full.splat", "fork": retained / f"{case}-instrumented.splat"}
        check(row["exact_phase383"] and row["detached_loss_cotangent_exact"] and
              split.profile.prior_cost.compare_checkpoints(codec, paths, identity, row["output_signatures"]) ==
              row["checkpoint_sha256"] == original["checkpoint_sha256"][case],
              "Archived Phase 417 checkpoint or detached cotangent differs")
    job = dict(original, stage=STAGES[scene], workload="fixed-raster-profile", phase417_report_sha256=P417_SHA,
               phase417_worker_sha256=worker["checkpoint"]["report_sha"])
    return job, original, anchor


def route(cases):
    check([row["case"] for row in cases] == ["active", "ordinary"], "Unexpected raster coverage")
    rankings = [split.routing(row) for row in cases]
    proposed = rankings[0]["leading_substage"]
    focus = (proposed if all(row["routing_eligible"] and row["leading_substage"] == proposed
                             for row in rankings) else "mixed-or-inconclusive")
    return rankings, focus


def execute(mx, job, directory):
    expected, original, anchor = binding(job["scene"])
    check(job == expected, "Unexpected Kitchen raster attribution job")
    outer = split.profile.instrument
    with patch.object(split.profile, "instrument", lambda *args: split.split_diagnostics(outer, *args)):
        result = baseline.execute(mx, original, directory)
    check(result["exact_gate"] and result["dispatch"] == anchor["dispatch"] and all(
        row["detached_loss_cotangent_exact"] and all(row[k] == old[k] for k in
            ("case", "camera", "output_signatures", "checkpoint_sha256"))
        for row, old in zip(result["cases"], anchor["cases"], strict=True)),
        "Phase 417 checkpoint, signatures or dispatch differ")
    rankings, focus = route(result["cases"])
    return dict(result, phase417_report_sha256=P417_SHA, phase417_worker_sha256=job["phase417_worker_sha256"],
                baseline_rankings=result["rankings"], rankings=rankings, next_focus=focus,
                routing_scope="Independently fenced Kitchen raster backward substages only.",
                diagnostic_scope=result["diagnostic_scope"] + " Backward substages overlap their enclosing span. "
                "Sort excludes key construction. Clamped VJP excludes cotangent preparation and can include "
                "the materialized forward evaluation.")


def worker(args):
    fd = lease.require_inherited_lease()
    job = json.loads(args.worker)
    try:
        expected = binding(job["scene"])[0]
        check(job == expected, "Unexpected fixed profile job")
        wheels = json.loads((args.out.parent / "wheel_cache_manifest.json").read_bytes())
        check(wheels == json.loads((HERE / prior.WHEELS).read_bytes()) and not wheels["missing"],
              "Fixed profile dependencies differ")
        guard.host_guard()
        import mlx.core as mx

        mx.set_cache_limit(6 * 2**30)
        before = resource(mx)
        with mx.stream(mx.gpu):
            result = execute(mx, job, args.out.parent)
        result["worker_resources"] = [before, resource(mx)]
        check(lease.require_inherited_lease() == fd, "Fixed profile worker lost the lease")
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
    check(result["exact_gate"] and result["kernel_factory_calls"] == result["dispatch"]["tile_calls"] == 42
          and result["dispatch"]["filter_axes"] == list(fixed.AXES) * 56 and
          result["dispatch"]["allocator_reads"] == 84 and
          (result["rankings"], result["next_focus"]) == route(result["cases"]),
          "Invalid fixed profile coverage or routing")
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
