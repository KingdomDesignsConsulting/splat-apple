"""Freeze Kitchen endpoint and measured-budget snapshot identities without opening final pixels."""

import argparse
import json
import math
from pathlib import Path
from statistics import median
from qualification_common import HERE, digest
from run_phase297_replay import check
from run_phase331_kitchen_three_arm import inputset
from run_phase334_kitchen_final import (
    ARMS, MAP_SHA, P331, P331_SHA, REPLAY_ELAPSED_LIMIT, SEEDS, SPLIT_SHA, checkpoint, verify_state,
)


def checked_report(path, phase):
    raw = json.loads(path.read_text())
    directory = path.with_name(path.stem + "_artifacts")
    manifest = raw["manifest"]
    count = 9 if phase == 331 else 6
    check(raw["phase"] == str(phase) and raw["status"] == "PASS" and
          raw["executed_verified"] == len(raw["workers"]) == count and raw["reused"] == 0 and
          manifest == json.loads((directory / "manifest.json").read_text()) and
          all(digest(HERE / name) == sha for name, sha in manifest["scripts"].items()),
          f"Incomplete or changed Phase {phase} receipt")
    claim = raw["lock_events"]
    check([e["event"] for e in claim] == ["acquired", "owner_closed"] and claim[0]["pid"] == claim[1]["pid"],
          "Training exclusivity evidence differs")
    return raw, directory


def group(raw):
    rows = {}
    for worker in raw["workers"]:
        job = worker["result"]["job"]
        if job["mode"] in ARMS:
            key = job["seed"], job["mode"]
            check(key not in rows, "Duplicate measured arm")
            rows[key] = worker
    check(set(rows) == {(seed, arm) for seed in SEEDS for arm in ARMS}, "Paired replay set differs")
    return rows


def staged_archive(result):
    records = result["archive"]
    steps = [r["step"] for r in records]
    check(steps == list(range(0, 601, 60)), "Archive must retain every observed state")
    elapsed = [r["observed_seconds"] for r in records]
    check(elapsed[0] == 0 and all(math.isfinite(t) for t in elapsed) and
          all(a < b for a, b in zip(elapsed, elapsed[1:])) and elapsed[-1] <= result["elapsed_seconds"] and
          elapsed[1:] == [r["observed_seconds"] for r in result["curve"]],
          "Archive times differ from measured replay observations")
    return records


def freeze(original_path, replay_path):
    check(digest(P331) == P331_SHA, "Independently audited Phase 331 selection changed")
    evidence = json.loads(P331.read_text())
    prepared, _, prep_receipt = inputset()
    check(digest(prepared / "receipt.json") == evidence["inputset_sha256"] and
          prep_receipt["map_receipt_sha256"] == MAP_SHA and evidence["screen"]["nomination_pass"] and
          digest(original_path) == evidence["report_sha256"], "Phase 331 nomination or input changed")
    source = {331: checked_report(original_path, 331), 332: checked_report(replay_path, 332)}
    original, repeated = [group(source[phase][0]) for phase in (331, 332)]
    budgets = {str(row["seed"]): row["common_seconds"] for row in evidence["screen"]["contrasts"]["combined"]}
    replay_matrix = source[332][0]["matrix"]
    gates = replay_matrix["gates"]
    check(all(gates[name] is True for name in ("complete_matched_archives", "same_run_continuation",
                                              "combined_endpoint_exact")), "Replay integrity gates failed")
    reported = {p["seed"]: p for p in replay_matrix["pairs"]}
    check(set(reported) == set(SEEDS), "Replay archive summary seed cohorts differ")
    odds, stability, selected = {}, [], []
    for seed in SEEDS:
        elapsed = {}
        for mode in ARMS:
            prior, replay = original[seed, mode], repeated[seed, mode]
            before, after = [pair["result"]["result"] for pair in (prior, replay)]
            check(all(before[k] == after[k] for k in ("identity", "cloud_sha256", "prepared_arrays_sha256", "initial"))
                  and before["sampler"] == after["sampler"] and
                  replay["result"]["job"]["inputset_sha256"] == evidence["inputset_sha256"] and
                  after["phase331_worker_sha256"] == prior["checkpoint"]["report_sha"] and
                  after["continuation_pass"] is True and len(after["steps"]) == 600 and [x["view"] for x in before["steps"]] == [x["view"] for x in after["steps"]],
                  "Measured replay changed the frozen input or exposure")
            archived = staged_archive(after)
            check(archived[-1]["state_sha256"] == after["step600_state_sha256"] and
                  archives_are_bound(source, after, archived, seed, mode, replay["checkpoint"]["report_sha"]),
                  "Repeated run state differs from its measurement")
            equal = before["step600_state_sha256"] == after["step600_state_sha256"]
            check(mode != "derivative-shuffle" or
                  (equal and before["curve"][-1]["metrics"] == after["curve"][-1]["metrics"] and
                   after["continuation_pass"]), "Deterministic replay failed its endpoint integrity check")
            elapsed[mode] = after["elapsed_seconds"]
            previous, current = [r["curve"][-1]["metrics"] for r in (before, after)]
            stability.append(dict(seed=seed, mode=mode, exact_step600_state=equal,
                                  repeated_psnr_delta=current["psnr"] - previous["psnr"],
                                  repeated_ssim_delta=current["ssim"] - previous["ssim"],
                                  replay_elapsed_seconds=after["elapsed_seconds"],
                                  initial_checkpoint_sha256=archived[0]["checkpoint_sha256"]))
            budget = budgets[str(seed)]
            endpoint = dict(seed=seed, mode=mode, evaluation="endpoint", source_phase=331,
                            step=600, checkpoint_sha256=before["checkpoint_sha256"],
                            state_sha256=before["step600_state_sha256"], identity=before["identity"],
                            observed_seconds=before["curve"][-1]["observed_seconds"],
                            worker_sha256=prior["checkpoint"]["report_sha"])
            choice = max((r for r in archived if r["observed_seconds"] <= budget), key=lambda r: r["step"])
            claimed = reported[seed]["arms"][mode]
            check(reported[seed]["budget_seconds"] == budget and
                  all(claimed[k] == choice[k] for k in ("step", "checkpoint_sha256", "state_sha256", "observed_seconds")),
                  "Independently selected measured snapshot differs from the replay summary")
            timed = dict(seed=seed, mode=mode, evaluation="matched-time", source_phase=332,
                         identity=after["identity"], worker_sha256=replay["checkpoint"]["report_sha"],
                         **{k: choice[k] for k in ("step", "checkpoint_sha256", "state_sha256", "observed_seconds")})
            for row in (endpoint, timed):
                verify_state(checkpoint(row, source), row)
                selected.append(row)
        odds[str(seed)] = elapsed[ARMS[1]] / elapsed[ARMS[0]]
        check(math.isfinite(odds[str(seed)]) and odds[str(seed)] > 0 and
              odds[str(seed)] == reported[seed]["elapsed_ratio"], "Invalid replay elapsed ratio")
    replay_median = median(odds.values())
    elapsed_pass = replay_median <= REPLAY_ELAPSED_LIMIT
    check(replay_median == replay_matrix["median_elapsed_ratio"] and gates["elapsed"] is elapsed_pass,
          "Replay elapsed evidence differs")
    return dict(
        phase=334, status="FROZEN", final_reads=0, phase328_manifest_sha256=SPLIT_SHA, map_receipt_sha256=MAP_SHA,
        phase331_report_sha256=digest(original_path), phase332_report_sha256=digest(replay_path),
        phase331_inputset_sha256=evidence["inputset_sha256"], budgets=budgets, replay_elapsed_ratios=odds,
        replay_elapsed_limit=REPLAY_ELAPSED_LIMIT, replay_elapsed_gate_pass=elapsed_pass,
        endpoint_replay_comparison=stability, snapshots=selected,
    )


def archives_are_bound(source, result, records, seed, mode, worker_sha):
    for point in records:
        row = dict(seed=seed, mode=mode, source_phase=332, identity=result["identity"], worker_sha256=worker_sha, **point)
        verify_state(checkpoint(row, source), row)
    return True


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase331-report", type=Path, required=True)
    parser.add_argument("--phase332-report", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    value = freeze(args.phase331_report, args.phase332_report)
    with args.out.open("x") as file:
        json.dump(value, file, sort_keys=True, separators=(",", ":"), allow_nan=False)
        file.write("\n")
    print(digest(args.out))
