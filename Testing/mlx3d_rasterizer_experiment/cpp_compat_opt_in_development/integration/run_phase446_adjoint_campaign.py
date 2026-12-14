"""Phases 446–450. Sustained fixed adjoint qualification in independent groups."""

from hashlib import sha256
import json
import os
from pathlib import Path
from statistics import median
import sys
from time import sleep
from unittest.mock import patch

import phase140_gpu_lease as lease
import phase412_gpu_admission as guard
import run_phase412_kitchen_sustained_filter as sustained
import run_phase413_room_filter as room
import run_phase424_adjoint_cost as screen
from qualification_common import HERE, command, digest, invariants, inventory, metadata, write_report
from run_phase297_replay import check

prior = sustained.prior
supervisor = sustained.supervisor
original_verify = sustained.verify_dispatch
MODULE = prior.MODULE.rsplit(".", 1)[0] + ".phase446_observe_adjoint"
CONTRACT = "phase291_320/PHASE446_450_ADJOINT_CONTRACT.md"
SOURCES = tuple(dict.fromkeys((Path(__file__).name, CONTRACT, "phase291_320/phase446_observe_adjoint.py",
                               *room.SOURCES, *screen.SOURCES)))
PINS = {"424": "bd9c2e89c14663dd746fda1cbb2a48a1045e8c4d098e65db8be360caaca3157e",
        "425": "3d8d3cf77eea4dfa3f56f3618e157a7be8373162e6b9fdbe9bdfb3831fbdf6e8"}
GROUPS = {"ab": ("447", 2), "ba": ("447", 2), "cold": ("448", 2), "room": ("449", 3)}
ARM = {"compact": "fixed", "fixed": "adjoint", "preview": "preview"}


def verified(path, sha, phase, count):
    with patch.dict(os.environ, PHASE446_ARCHIVE=str(path)):
        report, directory = prior.recovery.archived_supervisor("PHASE446_ARCHIVE", sha, phase, count)
    workers = prior.recovery.authenticated_workers(report, directory, lambda job: True)
    check(len(workers) == count and report["lock_events"][-1]["event"] == "owner_closed" and
          all(digest(HERE / key) == value for key, value in report["manifest"]["scripts"].items()),
          "Archive closure, sources or workers differ")
    return report, workers, directory


def controls():
    for scene, phase in screen.STAGES.items():
        report, rows, _ = verified(os.environ[f"PHASE446_P{phase}_REPORT"], PINS[phase], phase, 1)
        job = rows[0]["result"]["job"]
        matrix = screen.summarize(rows, [job])
        check(job["scene"] == scene and job["order"] == "descending" and
              job["phase423_report_sha256"] == screen.P423_SHA and job["tile_source_sha256"] == prior.TILE_SHA and
              job["candidate_source_sha256"] == digest(Path(screen.candidate.__file__)) and
              job["control_source_sha256"] == screen.candidate.FORWARD_SHA and
              report["matrix"] == matrix and matrix["disposition"] == "PASS", "Adjoint screen differs")
    proof = screen.candidate.cpu_preflight()
    kitchen = []
    for job in sustained.jobs("412"):
        route = ARM[job["route"]]
        mode = f"p{job['pair']}-{route}" if job["pair"] else job["mode"]
        kitchen.append(dict(job, stage="447" if job["pair"] else "448", route=route, mode=mode,
                            workload="sustained-adjoint", adjoint_proof=proof, adjoint_reports=PINS))
    rooms = [dict(job, stage="449", workload="room-adjoint", adjoint_proof=proof, adjoint_reports=PINS)
             for job in room.jobs("413")]
    return dict(ab=kitchen[:2], ba=kitchen[2:4], cold=kitchen[4:], room=rooms)


def verify(trace, route, start, end):
    check(route in ("fixed", "adjoint") and trace["route"] == route and
          trace["adjoint_axes"] == (["vertical", "horizontal"]*(end-start) if route == "adjoint" else []) and
          trace["adjoint_proof"] == screen.candidate.cpu_preflight(), "Adjoint observation differs")
    original_verify(dict(trace, route="fixed"), "fixed", start, end)


def verify_room(trace, route, start, end):
    check(route == "fixed", "Room observer route differs")
    verify(trace, "adjoint", start, end)


def execute(directory, job, fd, groups):
    if job["stage"] == "449":
        def launch(folder, name, descriptor, module, args):
            check(module == room.MODULE, "Unexpected Room observer")
            return prior.child(folder, name, descriptor, MODULE, ["room", *args])

        with patch.object(room, "child", launch), patch.object(sustained, "verify_dispatch", verify_room):
            return room.execute(directory, job, fd, groups["room"])
    matrix = groups["ab"] + groups["ba"] + groups["cold"]
    reference = prior.binding()
    with (patch.object(prior, "jobs", return_value=matrix), patch.object(prior, "binding", return_value=reference),
          patch.object(prior, "MODULE", MODULE), patch.object(prior, "BASE_TILE_SHA", prior.TILE_SHA)):
        result = prior.execute(directory, job, fd)
    if job["route"] != "preview":
        verify(result["trace"], job["route"], job["start"], job["end"])
        check(all(result[k] for k in ("exact_prefix", "exact_checkpoint", "exact_endpoint",
              "exact_exposure", "exact_directional")) and result["checkpoint_fields"] == 19,
              "Training identity differs")
    else:
        check(result["exact_preview"], "Cold preview differs")
    return result


def worker(args):
    fd = lease.require_inherited_lease()
    job = json.loads(args.worker)
    try:
        groups = controls()
        wheels = prior.read(args.out.parent / "wheel_cache_manifest.json")
        check(any(job in matrix for matrix in groups.values()) and
              wheels == prior.read(HERE / supervisor.WHEELS) and not wheels["missing"],
              "Worker identity or dependencies differ")
        result = execute(args.out.parent, job, fd, groups)
        check(lease.require_inherited_lease() == fd, "Adjoint worker lost lease")
    finally:
        sleep(4)
    checksum = sha256(json.dumps(result, sort_keys=True, allow_nan=False).encode()).hexdigest()
    write_report(args.out, dict(status="PASS", job=job, invariants=invariants(), runtime=metadata(),
                               dependency_inventory_sha=supervisor.hash_inventory(inventory()), result=result,
                               output_checksums={"result": checksum}))
    return 0


def timing(full):
    pairs = []
    for i, order in enumerate((("fixed", "adjoint"), ("adjoint", "fixed")), 1):
        arms = full[(i-1)*2:i*2]
        check(tuple(row["route"] for row in arms) == order and all(
            row["pair"] == i and row["start"] == 0 and row["end"] == 600 and
            0 < row["training_seconds"] <= row["wall_seconds"] for row in arms), "Paired order or clock differs")
        times = {row["route"]: row["training_seconds"] for row in arms}
        pairs.append(dict(pair=i, order=list(order), training_seconds=times, paired_ratio=times["adjoint"]/times["fixed"]))
    ratios = [row["paired_ratio"] for row in pairs]
    spreads = {route: max(row["training_seconds"][route] for row in pairs) /
                      min(row["training_seconds"][route] for row in pairs) for route in ("fixed", "adjoint")}
    spread = max(ratios)/min(ratios)
    jitter = max(spreads.values()) <= prior.prior_loss.ARM_SPREAD_LIMIT and spread <= prior.prior_loss.PAIR_SPREAD_LIMIT
    return dict(jitter_gate=jitter, cost_gate=jitter and median(ratios) <= prior.prior_loss.COST_LIMIT,
                median_paired_ratio=median(ratios), paired_ratio_spread=spread, arm_spreads=spreads, pairs=pairs)


def summarize(group, rows, matrix, earlier):
    ordered = sorted(supervisor.indexed(rows, matrix).values(), key=lambda r: r["job"]["block"])
    check([row["job"] for row in ordered] == matrix, "Wrong campaign order")
    results = [entry["result"] for entry in ordered]
    if group == "room":
        with patch.object(sustained, "verify_dispatch", verify_room):
            return room.summarize(results)
    chain = earlier + results
    check(len({r[k] for r in chain for k in ("worker_pid", "cli_pid")}) == 2*len(chain) and
          all(r["lease_inherited"] and r["returncode"] == 0 for r in chain) and
          [r["route"] for r in chain] == ["fixed", "adjoint", "adjoint", "fixed", "adjoint", "preview"][:len(chain)],
          "Kitchen lease, child or route differs")
    for row in chain:
        if row["route"] != "preview":
            verify(row["trace"], row["route"], row["start"], row["end"])
            check(row["checkpoint_fields"] == 19 and all(row[k] for k in (
                  "exact_prefix", "exact_checkpoint", "exact_endpoint", "exact_exposure", "exact_directional")),
                  "Kitchen training comparison differs")
    check(all(r["trace"][key] == chain[0]["trace"][key] for key in prior.COMPARE_TRACES for r in chain[:4]),
          "Continuous traces differ")
    metrics = timing(chain[:4]) if len(chain) >= 4 else {}
    if group == "cold":
        alias = {"fixed": "compact", "adjoint": "tiles", "preview": "preview"}
        replay = prior.summarize([dict(r, route=alias[r["route"]]) for r in chain])
        check(replay["exact_gate"] and all(metrics[k] == replay[k] for k in
              ("median_paired_ratio", "jitter_gate", "cost_gate", "paired_ratio_spread")),
              "Kitchen cold restart, preview or timing gate differs")
        metrics.update(exact_cold_suffix_traces=True, exact_cold_public_preview=True)
    return dict(exact_gate=True, workers=results, development_reads=0, final_reads=0, **metrics)


def history(groups, previous):
    kitchen, verified_groups = [], {}
    runtime = None
    for group, (sha, path) in zip(GROUPS, previous):
        report, rows, directory = verified(path, sha, *GROUPS[group])
        check(runtime in (None, report["runtime_dependency_sha256"]) and
              all(name in report["manifest"]["scripts"] for name in SOURCES), "Prior environment differs")
        runtime = report["runtime_dependency_sha256"]
        recorded = dict(summarize(group, rows, groups[group], kitchen),
                        prior=[sha for sha, _ in previous[:len(verified_groups)]])
        check(recorded == report["matrix"], "Prior group summary differs")
        for job, result in zip(groups[group], recorded["workers"], strict=True):
            name = room.label(job)
            check(digest(directory / f"{name}.telemetry.json") == result["telemetry_sha256"] and
                  prior.read(directory / f"{name}.telemetry.json") == result.get("trace", result.get("telemetry")),
                  "Prior trace file differs")
            out = directory / f"{name}.private"
            check(digest(out / "receipt.json") == result["receipt_sha256"], "Prior CLI receipt differs")
            if job["mode"] in ("cold-preview", "preview"):
                check(digest(out / "preview.png") == result["png_sha256"], "Prior PNG differs")
            else:
                check(digest(out / "model.splat") == result["checkpoint_sha256"] and
                      digest(out / "preview.json") == result["preview_descriptor_sha256"], "Prior endpoint differs")
        if group != "room":
            kitchen.extend(recorded["workers"])
        verified_groups[group] = recorded
    return kitchen, verified_groups, runtime


def windows(control, candidate, start, end):
    """Compare identical step ranges, excluding unmatched prefix steps."""
    metrics = ("active", "cache", "active_plus_cache", "peak", "rss")
    def series(trace):
        rows = {}
        for row in trace["allocator"]:
            step = row["step"]
            if start < step <= end:
                rows[step] = dict(row, active_plus_cache=row["active"] + row["cache"])
        check(list(rows) == list(range(start+1, end+1)) and all(
            isinstance(row[k], int) and row[k] >= 0 for row in rows.values() for k in metrics),
            "Allocator series incomplete")
        return rows
    a, b = series(control), series(candidate)
    result = []
    for first in range(start+1, end+1, 60):
        steps = range(first, min(end, first+59)+1)
        entry = {}
        for key in metrics:
            delta = [b[i][key] - a[i][key] for i in steps]
            entry[key] = dict(maximum_control=max(a[i][key] for i in steps),
                              maximum_candidate=max(b[i][key] for i in steps),
                              median_matched_delta=median(delta), minimum_matched_delta=min(delta),
                              maximum_matched_delta=max(delta))
        result.append(dict(first=first, last=steps[-1], metrics=entry))
    return result


def memory_report(groups):
    comparisons = {}
    for group in ("ab", "ba"):
        arms = {row["route"]: row["trace"] for row in groups[group]["workers"]}
        comparisons[group] = windows(arms["fixed"], arms["adjoint"], 0, 600)
    comparisons["kitchen_cold_vs_continuous_adjoint"] = windows(
        groups["ab"]["workers"][1]["trace"], groups["cold"]["workers"][0]["trace"], 119, 600)
    full, cold, _ = groups["room"]["workers"]
    comparisons["room_cold_vs_continuous_adjoint"] = windows(full["telemetry"], cold["telemetry"], 117, 241)
    return dict(comparisons=comparisons, units="bytes",
                interpretation="Candidate minus control. Peak and RSS reflect high water marks. "
                "Cold and continuous processes have different allocation histories.")


def main():
    cli = supervisor.parser()
    cli.add_argument("--group", choices=["bind", *GROUPS, "memory"], required=False)
    cli.add_argument("--cpu-preflight", action="store_true")
    cli.add_argument("--prior", nargs=2, action="append", default=[], metavar=("SHA256", "REPORT"))
    args = cli.parse_args()
    check(not os.path.lexists(args.out), "Fresh output required")
    if args.worker:
        return worker(args)
    group = args.group
    groups = controls()
    sources = {name: digest(HERE / name) for name in SOURCES}
    check(args.resume_from is None and args.stop_after is None and group is not None, "Require fresh group")
    if group == "bind":
        check(args.cpu_preflight and not args.prior and "mlx.core" not in sys.modules, "CPU binding only")
        write_report(args.out, dict(status="PASS", phase="446", groups=groups, source_sha256=sources))
        return 0
    check(len(args.prior) == [*GROUPS, "memory"].index(group), "Require ordered full campaign history")
    earlier, records, runtime = history(groups, args.prior)
    previous = [sha for sha, _ in args.prior]
    if group == "memory":
        check(args.cpu_preflight and "mlx.core" not in sys.modules, "CPU memory analysis only")
        write_report(args.out, dict(status="PASS", phase="450", prior=previous,
                                   source_sha256=sources, **memory_report(records)))
        return 0
    matrix = groups[group]
    phase = GROUPS[group][0]
    if args.cpu_preflight:
        check("mlx.core" not in sys.modules, "MLX imported during CPU preflight")
        write_report(args.out, dict(status="PASS", phase=phase, jobs=matrix, prior=previous, source_sha256=sources))
        return 0
    rc, cpu, _ = command(["sysctl", "-n", "machdep.cpu.brand_string"], timeout=10)
    check(args.attest_m4 and rc == 0 and cpu.strip() == "Apple M4", "Require fresh M4 campaign")

    def finish(rows, stage):
        check(stage == phase and all(runtime in (None, row["result"]["dependency_inventory_sha"]) for row in rows),
              "Unexpected phase or dependency inventory")
        return dict(summarize(group, rows, matrix, earlier), prior=previous)

    with (patch.object(lease, "LEGACY", guard.LEGACY),
          patch.object(lease, "legacy_pids", guard.campaign_legacy_pids),
          patch.object(supervisor.admission, "CEILING", supervisor.GPU_CEILING),
          patch.object(supervisor.training_lease, "stable_gate", guard.admission)):
        return supervisor.campaign(args, phase, Path(__file__).name, lambda stage: matrix, finish, SOURCES)


if __name__ == "__main__":
    raise SystemExit(main())
