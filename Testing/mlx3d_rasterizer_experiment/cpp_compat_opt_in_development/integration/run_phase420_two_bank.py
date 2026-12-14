"""Guard a two-bank tile witness and conditional Kitchen and Room cost measurements."""

import json
import os
from pathlib import Path
from statistics import median
import sys
from types import SimpleNamespace
from unittest.mock import patch

import phase140_gpu_lease as lease
import phase412_gpu_admission as guard
import run_phase401_kitchen_subgroup_liveness as engine
import run_phase419_fixed_raster_profile as profile
from phase291_320 import phase387_loss_candidate as compact, phase409_fixed_filter as fixed, phase420_two_bank as banks
from qualification_common import HERE, command, digest, write_report
from run_phase297_replay import check

raster_binding = profile.binding
prior = profile.prior
recovery = profile.baseline.recovery
original = banks.original
STAGES = {"420": "synthetic", "421": "kitchen", "422": "room"}
CONTRACT = "phase291_320/PHASE420_422_TWO_BANK_CONTRACT.md"
SOURCES = tuple(dict.fromkeys((Path(__file__).name, CONTRACT, "phase291_320/phase420_two_bank.py",
                              Path(engine.__file__).name, *engine.SOURCES, *profile.SOURCES)))


def pin_file(phase):
    return f"phase291_320/phase{phase}_two_bank_control.json"


def sources(stage):
    return (*SOURCES, *(pin_file(k) for k in STAGES if k <= stage))


def archived(stage, expected):
    previous = str(int(stage)-1)
    pin = json.loads((HERE / pin_file(stage)).read_bytes())
    check(pin["stage"] == previous and Path(pin["name"]).name == pin["name"] and
          pin["name"].startswith(f"phase{previous}-") and len(pin["sha256"]) == 64,
          "Missing reviewed prior report pin")
    path = Path(os.environ["PHASE384_P383_REPORT"]).resolve(strict=True).parent / pin["name"]
    with patch.dict(os.environ, PHASE420_CONTROL=str(path)):
        report, directory = recovery.archived_supervisor("PHASE420_CONTROL", pin["sha256"], previous, 1)
    worker, = recovery.authenticated_workers(report, directory, lambda job: job == expected)
    result = (profile if previous == "419" else sys.modules[__name__]).summarize([worker], [expected])
    check(result == report["matrix"] and report["manifest"]["jobs"] == [expected] and
          report["lock_events"][-1]["event"] == "owner_closed" and result["exact_gate"] and
          all(digest(HERE / key) == value for key, value in report["manifest"]["scripts"].items()),
          "Predecessor matrix, coverage, admission or source changed")
    return dict(pin, worker=worker["checkpoint"]["report_sha"]), result, directory


def jobs(stage):
    check(stage in STAGES and (engine.WARM, engine.PAIRS, engine.RATIO_LIMIT, prior.GPU_CEILING) == (2, 12, .98, 15),
          "Unknown stage or measurement limits")
    attribution, control, anchor = raster_binding()
    receipt, measured, folder = archived("420", attribution)
    evidence = original.attribution_rows(measured["cases"], measured["rankings"])
    check(measured["next_focus"] == "backward_tiles" and all(row["attribution_gate"] for row in evidence) and
          measured["dispatch"] == anchor["dispatch"] and all(
              all(row[k] == old[k] for k in ("case", "camera", "output_signatures", "checkpoint_sha256")) and
              all(digest(folder / f"profile-kitchen.private/{row['case']}-{route}.splat") == row["checkpoint_sha256"]
                  for route in ("full", "instrumented"))
              for row, old in zip(measured["cases"], anchor["cases"], strict=True)),
          "The authenticated Kitchen backward profile did not route to tile partials")
    proof = banks.cpu_preflight()
    witness = dict(kind="synthetic", workload="two-bank-stress", mode="tiles", block=0, density=0, seed=420,
                   gpu_ceiling=15, stage="420", scene="synthetic", phase419=receipt, evidence=evidence, proof=proof)
    if stage == "420":
        return [witness]
    stress, tested, folder = archived("421", witness)
    check(tested["disposition"] == "PASS" and all(
        digest(folder / "two-bank.private" / f"stress-{row['shift']}-{route}.npy") == raw
        for row in tested["stress"] for route, raw in row["partials_sha256"].items()),
        "Synthetic witness failed or stress arrays changed")
    kitchen = dict(control, workload="two-bank-cost", stage="421", phase419=receipt, phase420=stress, proof=proof)
    if stage == "421":
        return [kitchen]
    trained, result, folder = archived("422", kitchen)
    check(result["disposition"] == "PASS" and result["cost_gate"] and all(
        digest(folder / result["artifact_subdirectory"] / f"{row['case']}-{route}{suffix}") == row[key][route]
        for row in result["cases"] for route in engine.ROUTES
        for suffix, key in ((".splat", "checkpoint_sha256"), ("-partials.npy", "partials_sha256"),
                            ("-plan.npz", "plan_sha256"))), "Kitchen cost gate or evidence differs")
    room = profile.baseline.binding("room")[0]
    return [dict(room, workload="two-bank-cost", stage="422", phase419=receipt, phase420=stress,
                 phase421=trained, proof=proof)]


def paired(mx, job, directory, shape, control, modified):
    from mlx_gs.training import deterministic_shape_keyfix as keyfix

    stage, scene = job["stage"], job["scene"]
    current = engine.profile.prior_binding(scene)
    check(keyfix._backward is shape._backward and shape._backward.__globals__ is vars(shape) and
          job["tile_source_sha256"] == banks.CONTROL and job["header_sha256"] == banks.HEADER and
          job["filter_proof"] == fixed.cpu_preflight() and current[4]["slots"] == job["slots"] and
          current[4]["descriptor_sha256"] == job["descriptor_sha256"] and
          all(job["checkpoint_sha256"][key] == digest(value) for key, value in current[6].items()),
          "Control state, filter or backward implementation changed")
    stats = dict(routes=[], axes=[], hosts=[], memory_reads=0)
    axis, monitor = fixed.kernel, engine.memory

    def tracked(route, kernels):
        def invoke(**kwargs):
            count = kwargs["inputs"][4].size
            check(0 < count <= 2_000_000, "Interaction limit exceeded")
            result = kernels[1](**kwargs)
            stats["routes"].append(route)
            return result
        return kernels[0], invoke, kernels[2]

    def filter_axis(extent, name):
        kernel = axis(extent, name)

        def invoke(**kwargs):
            result = kernel(**kwargs)
            stats["axes"].append(name)
            return result
        return invoke

    def guarded_memory(device):
        index = stats["memory_reads"]
        if index < 4 or (index-4) % 8 == 0:
            stats["hosts"].append(guard.host_guard())
        stats["memory_reads"] += 1
        return monitor(device)

    baseline = tracked("baseline", control)
    experimental = tracked("candidate", modified)

    def changed(stock):
        check(stock is baseline, "Unexpected subgroup reference kernel")
        return experimental

    proxy = SimpleNamespace(candidate_kernels=changed, liveness=original.liveness, TILE_INPUTS=original.TILE_INPUTS,
                            source_hash=original.source_hash)
    inherited = directory / "kitchen-liveness.private"
    private = directory / f"{scene}-two-bank.private"
    check(not inherited.exists() and not private.exists(), "Require fresh paired output")
    with (patch.object(shape, "backward_kernels", lambda: baseline), patch.object(engine, "candidate", proxy),
          patch.object(engine, "STAGE", stage), patch.object(engine, "jobs", lambda requested: [job] if requested == stage else []),
          patch.object(engine, "inputs", lambda: (*current[:7], job["phase419"])),
          patch.object(compact, "make_loss", fixed.make_loss), patch.object(fixed, "kernel", filter_axis),
          patch.object(engine, "memory", guarded_memory)):
        try:
            result = engine.execute(mx, job, directory)
        finally:
            if inherited.exists():
                inherited.rename(private)
    stats["hosts"].append(guard.host_guard())
    return dict(result, scene=scene, artifact_subdirectory=private.name, dispatch=stats)


def execute(mx, job, directory):
    from mlx_gs.training import deterministic_shape as shape

    lease.require_inherited_lease()
    stock = shape.backward_kernels()
    control = original.candidate_kernels(stock)
    modified = banks.candidate_kernels(control)
    check(len({id(k[1]) for k in (stock, control, modified)}) == 3 and
          all(control[i] is modified[i] is stock[i] for i in (0, 2)), "Unexpected factor, tile or reducer")
    directory = Path(directory)
    if job["stage"] != "420":
        return paired(mx, job, directory, shape, control, modified)
    private = directory / "two-bank.private"
    private.mkdir(mode=0o700)
    synthetic = engine.synthetic(mx, control, modified)
    rows = banks.stress(mx, engine, control, modified, private, guard)
    passed = synthetic["exact"] and synthetic["positive_negative_partial"] and all(row["exact"] for row in rows)
    return dict(scene="synthetic", disposition="PASS" if passed else "NUMERICAL_FAIL", stress=rows,
                synthetic=synthetic, exact_gate=passed, image_reads=0, final_host=guard.host_guard())


def summarize(rows, matrix):
    worker, = prior.indexed(rows, matrix).values()
    job, = matrix
    result = worker["result"]
    check(worker["job"] == job and job["proof"] == banks.cpu_preflight() and result["scene"] == job["scene"],
          "Worker job or proof mismatch")
    if job["stage"] == "420":
        stress = result["stress"]
        check([row["shift"] for row in stress] == list(range(4)) and
              all(row["slots"] == sum(banks.LENGTHS) and row["exact"] ==
                  (row["partials_sha256"]["control"] == row["partials_sha256"]["candidate"]) for row in stress),
              "Incomplete synthetic coverage")
        return result
    active, ordinary = result["cases"]
    check([active["case"], ordinary["case"]] == ["active", "ordinary"] and result["prepared_target_reads"] == 2,
          "Incomplete paired coverage")
    expected = list(engine.ROUTES)*3  # synthetic and two untimed diagnostics
    timing = result["opportunity_gate"] and result["synthetic"]["exact"] and result["synthetic"]["positive_negative_partial"] and all(
        row["exact"] for row in result["cases"])
    for index, row in enumerate(result["cases"]):
        if not timing:
            check(row["timing"] is None, "Attempted timing after failed gate")
            continue
        data = row["timing"]
        samples = data["measured_pairs"]
        check(len(data["warm_pairs"]) == 2 and len(samples) == 12, "Incomplete timing coverage")
        for k, pair in enumerate(data["warm_pairs"] + samples):
            order = list(engine.ROUTES)[::(-1)**((k+index)%2)]
            check(pair["order"] == order and all(pair["observations"][route]["elapsed_ns"] > 0 for route in order),
                  "Timing order or elapsed duration differs")
            expected.extend(order)
        ratios = [p["observations"]["candidate"]["elapsed_ns"]/p["observations"]["baseline"]["elapsed_ns"]
                  for p in samples]
        check(data["paired_ratios"] == ratios and data["median_paired_ratio"] == median(ratios) and
              data["cost_gate"] == (data["exact"] and median(ratios) <= .98), "Cost calculation differs")
    stats = result["dispatch"]
    check(stats["routes"] == expected and stats["axes"] == list(fixed.AXES)*(len(expected)-2) and
          stats["memory_reads"] == (116 if timing else 4) and len(stats["hosts"]) == (19 if timing else 5),
          "Dispatch, filter or guard coverage differs")
    return result


def main():
    cli = prior.parser()
    cli.add_argument("--cpu-preflight", action="store_true")
    cli.add_argument("--phase", choices=STAGES)
    args = cli.parse_args()
    check(not os.path.lexists(args.out), "Require a fresh report path")
    if args.worker:
        # Retain authenticated worker setup, inventory, lease and four-second settling.
        with (patch.object(profile, "binding", lambda scene: jobs(dict(zip(STAGES.values(), STAGES))[scene])),
              patch.object(profile, "execute", execute)):
            return profile.worker(args)
    stage = args.phase
    check(stage in STAGES and args.resume_from is None and args.stop_after is None, "Require one fresh worker")
    matrix = jobs(stage)
    if args.cpu_preflight:
        check("mlx.core" not in sys.modules, "CPU preflight imported MLX")
        write_report(args.out, dict(status="PASS", phase=stage, jobs=matrix, image_reads=0,
                                    source_sha256={name: digest(HERE / name) for name in sources(stage)}))
        return 0
    rc, cpu, _ = command(["sysctl", "-n", "machdep.cpu.brand_string"], timeout=10)
    check(args.attest_m4 and rc == 0 and cpu.strip() == "Apple M4", "Verified Apple M4 host required")
    with (patch.object(lease, "LEGACY", guard.LEGACY), patch.object(lease, "legacy_pids", guard.campaign_legacy_pids),
          patch.object(prior.admission, "CEILING", prior.GPU_CEILING),
          patch.object(prior.training_lease, "stable_gate", guard.admission)):
        return prior.campaign(args, stage, Path(__file__).name, lambda requested: matrix,
                              lambda rows, requested: summarize(rows, matrix), sources(stage))


if __name__ == "__main__":
    raise SystemExit(main())
