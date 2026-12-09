"""Verify Kitchen's sealed scoring receipts and recompute the paired decision on CPU."""

import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import mean, median
import sys

from audit_phase323_independent_resume import check, digest, read
from audit_phase332_kitchen_archive_replay import gate

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from run_phase334_kitchen_final import ARMS, EVALUATIONS, RESULTS, STAGE, jobs, selection


def resources(sample):
    mem = sample["allocator"]
    check(sample["free_pct"] >= 20 and sample["thermal"] and
          not any(word in sample["thermal"].lower() for word in ("critical", "severe")) and
          min(mem["active"], mem["peak"], mem["cache"]) >= 0 and
          mem["active"] + mem["cache"] <= 13 * 2**30, "Sealed evaluator resource check differs")


def validate_worker(entry, job, directory, raw, names):
    expected_name = f'real_kitchen-final_256x192_{job["block"]}_paired'
    path = directory / f"{expected_name}.json"
    worker, mark = read(path), read(path.with_suffix(".checkpoint.json"))
    check(entry["name"] == expected_name and entry["result"] == worker and entry["checkpoint"] == mark and
          worker["job"] == mark["job"] == job and mark["manifest"] == raw["manifest"] and
          worker["status"] == "PASS" and worker["dependency_inventory_sha"] == raw["runtime_dependency_sha256"] and
          mark["returncode"] == 0 and mark["report_sha"] == digest(path) and
          mark["log_sha"] == digest(path.with_suffix(".log")) and
          Path(mark["original"]).resolve(strict=True) == directory, "Sealed worker provenance differs")
    utilization = gate(mark)
    record = RESULTS / f'phase334-kitchen-final-{job["seed"]}.started'
    result = worker["result"]
    encoded = json.dumps(result, sort_keys=True, allow_nan=False).encode()
    check(digest(record) == result["reservation_sha256"] and worker["output_checksums"] ==
          {"reservation": digest(record), "metrics": hashlib.sha256(encoded).hexdigest()} and
          result["views"] == len(names) == 12 and
          result["unique_checkpoints"] == len({s["checkpoint_sha256"] for s in job["snapshots"]}),
          "Sealed worker score evidence differs")
    resources(result["end_resources"])
    header, *events = [json.loads(line) for line in record.read_text().splitlines()]
    check(header == dict(event="reserved", seed=job["seed"], selection_sha256=job["selection_sha256"],
                         localization_sha256=job["localization_sha256"]) and len(events) == 2 * len(names),
          "Sealed exposure reservation differs")
    labels = {f"{evaluation}/{arm}" for evaluation in EVALUATIONS for arm in ARMS}
    check(set(result["labels"]) == labels, "Incomplete score comparisons")
    for i, name in enumerate(names):
        admitted, scored = events[2*i:2*i+2]
        check(admitted["event"] == "admitted" and scored["event"] == "scored" and
              admitted["view"] == scored["view"] == name and set(scored["scores"]) == labels,
              "Final view reservation or admission order differs")
        resources(admitted["resources"])
        for label, score in scored["scores"].items():
            check(dict(view=name, **score) == result["labels"][label]["per_view"][i] and
                  math.isfinite(score["psnr"]) and math.isfinite(score["ssim"]) and
                  0 <= score["interactions"] <= 2_000_000 and
                  score["allocator"]["active"] + score["allocator"]["cache"] <= 13 * 2**30,
                  "Per-view metrics or bound differs")
    for value in result["labels"].values():
        check(len(value["per_view"]) == 12 and all(
            mean(row[metric] for row in value["per_view"]) == value[metric] for metric in ("psnr", "ssim")),
            "Reported final mean differs")
    return utilization, result


def compute_decision(rows, ratios, limit):
    pairs = {}
    for evaluation in EVALUATIONS:
        pairs[evaluation] = []
        for seed, result in rows.items():
            a, b = [result["labels"][f"{evaluation}/{arm}"] for arm in ARMS]
            pairs[evaluation].append({
                "seed": seed, "original_psnr": a["psnr"], "candidate_psnr": b["psnr"],
                "original_ssim": a["ssim"], "candidate_ssim": b["ssim"],
                "psnr_delta": b["psnr"] - a["psnr"], "ssim_delta": b["ssim"] - a["ssim"],
            })
    aggregates = {kind: {"median_psnr_delta": median(row["psnr_delta"] for row in cohort),
                         "minimum_ssim_delta": min(row["ssim_delta"] for row in cohort)}
                  for kind, cohort in pairs.items()}
    ratio = median(ratios.values())
    gates = {"elapsed": ratio <= limit,
             "endpoint_psnr": aggregates["endpoint"]["median_psnr_delta"] >= .30,
             "matched_time_psnr": aggregates["matched-time"]["median_psnr_delta"] >= 0,
             "endpoint_ssim": aggregates["endpoint"]["minimum_ssim_delta"] >= -.005,
             "matched_time_ssim": aggregates["matched-time"]["minimum_ssim_delta"] >= -.005}
    return dict(pairs=pairs, aggregates=aggregates, replay_median_elapsed_ratio=ratio, replay_elapsed_limit=limit,
                gates=gates, qualified=all(gates.values()))


def audit(report, poses):
    raw = read(report)
    directory = report.with_name(report.stem + "_artifacts").resolve(strict=True)
    manifest = raw["manifest"]
    spec, selection_sha = selection()
    definitions = jobs(STAGE)
    lease = raw["lock_events"]
    check(raw["status"] == "PASS" and raw["phase"] == manifest["phase"] == STAGE and
          raw["executed_verified"] == len(raw["workers"]) == len(definitions) == 3 and raw["reused"] == 0 and
          manifest == read(directory / "manifest.json") and
          all(digest(HERE.parent / name) == sha for name, sha in manifest["scripts"].items()) and
          read(directory / "wheel_cache_manifest.json") == read(HERE / "wheels.json") and
          [row["event"] for row in lease] == ["acquired", "owner_closed"] and lease[0]["pid"] == lease[1]["pid"],
          "Final physical receipt does not establish complete guarded execution")
    final = read(poses)
    check(digest(poses) == definitions[0]["localization_sha256"] and len(final["poses"]) == 12,
          "Final pose evidence differs")
    checked = {}
    for entry, job in zip(raw["workers"], definitions, strict=True):
        gpu, result = validate_worker(entry, job, directory, raw, sorted(final["poses"]))
        checked[job["seed"]] = (gpu, result)
    decision = compute_decision({seed: result for seed, (_, result) in checked.items()},
                                spec["replay_elapsed_ratios"], spec["replay_elapsed_limit"])
    check(decision == raw["matrix"] and decision["gates"]["elapsed"] is spec["replay_elapsed_gate_pass"],
          "Final paired qualification differs")
    return dict(phase=334, scope="Kitchen within-acquisition sealed final-view comparison",
                physical_workers=len(checked), final_views=12, status="VERIFIED",
                report_sha256=digest(report), scoring_selection_sha256=selection_sha,
                localization_sha256=digest(poses), final_score_records=3*2*2*12,
                max_gpu_admission_pct=max(u for gpu, _ in checked.values() for u in gpu),
                replay_elapsed_ratios=spec["replay_elapsed_ratios"], decision=decision)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--poses", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.report, args.poses)
    with args.out.open("x") as file:
        json.dump(result, file, indent=2, sort_keys=True, allow_nan=False)
        file.write("\n")
