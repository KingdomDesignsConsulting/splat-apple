"""Reopen Phase 373 native evidence and verify the frozen compaction cost gate."""
import argparse
from datetime import datetime
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import median
import subprocess

import numpy as np


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
PARENT = "56bf2861fde5862a2bc2ec8d7eb1166ad5d4f278e06b7dd9c539ffc9959f783c"
OMISSION = "08c4105b4e422370ecdbb081aa41cd184c4b8923104375bafd462c6b8b180259"
CASES = {"kitchen": ((480, 640, 3), 880), "room": ((256, 384, 3), 310)}
PAIRS, RATIO, THRESHOLD = 6, .95, np.float32(1/255)


def check(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def tensor_sha(array):
    return sha256(array.tobytes()).hexdigest()


def artifacts(path):
    return path.with_name(path.stem + "_artifacts")


def verify_sources(report, tree):
    sources = report["manifest"]["scripts"]
    for path, expected in sources.items():
        relative = (HERE.parent / path).resolve().relative_to(ROOT)
        content = subprocess.check_output(["git", "-C", str(ROOT), "--no-replace-objects",
                                           "show", f"{tree}:{relative}"])
        check(sha256(content).hexdigest() == expected, f"Frozen source differs: {path}")
    return len(sources)


def verify_timing(result):
    samples = result["timed_pairs"]
    check(len(samples) == PAIRS, "Number of measured pairs differs")
    for index, pair in enumerate(samples):
        order = ["baseline", "candidate"] if index % 2 == 0 else ["candidate", "baseline"]
        check(pair["order"] == order and all(math.isfinite(pair[name + "_seconds"]) and
              pair[name + "_seconds"] > 0 for name in order), "Pair order or duration differs")
    baseline = median(pair["baseline_seconds"] for pair in samples)
    candidate = median(pair["candidate_seconds"] for pair in samples)
    ratio = median(pair["candidate_seconds"]/pair["baseline_seconds"] for pair in samples)
    check((baseline, candidate, ratio, ratio <= RATIO) ==
          (result["baseline_median_seconds"], result["candidate_median_seconds"],
           result["paired_ratio_median"], result["scene_cost_gate"]), "Timing verdict differs")
    return dict(timed_pairs=samples, baseline_median_seconds=baseline,
                candidate_median_seconds=candidate, paired_ratio_median=ratio,
                scene_cost_gate=ratio <= RATIO)


def verify_case(name, result, certificate, original, checked, measured):
    check(digest(original) == certificate["source_capture_sha256"] and
          digest(checked) == certificate["output_archive_sha256"] and
          digest(measured) == result["audit_archive_sha256"], "Native archive hash differs")
    shape, witness_id = CASES[name]
    with (np.load(original, allow_pickle=False) as captured,
          np.load(checked, allow_pickle=False) as alpha,
          np.load(measured, allow_pickle=False) as probe):
        ids, offsets = captured["ids"], captured["offsets"]
        mask = probe["keep_mask"]
        check(ids.dtype == offsets.dtype == mask.dtype == np.int32 and ids.shape == mask.shape and
              np.all((mask == 0) | (mask == 1)) and
              tensor_sha(ids) == certificate["original_ids_sha256"] and
              tensor_sha(offsets) == certificate["original_offsets_sha256"], "Original list or probe mask differs")
        keep = mask == 1
        tiles = np.repeat(np.arange(len(offsets)-1, dtype=np.int64), np.diff(offsets))
        retained_witness = captured["stable_ids"][ids] == witness_id
        nominated_entries, positive = alpha["entries"], alpha["active_controls"]
        below = ~positive
        allowed = nominated_entries[below]
        permitted = np.isin((tiles << 32) | ids.astype(np.int64),
                            (allowed[:, 0].astype(np.int64) << 32) | allowed[:, 1])
        check(int(permitted.sum()) == certificate["proposal_interactions"] and
              np.all(alpha["maximum_alpha"][below] < THRESHOLD) and
              not np.any(alpha["counts"][below, 1:]) and
              int((~keep).sum()) == result["native_omitted_interactions"] > 0 and
              not np.any(~keep & (~permitted | retained_witness)) and
              int(retained_witness.sum()) == result["active_witness_memberships_retained"],
              "Candidate omissions are outside certified scope or remove witness")
        expected_offsets = np.r_[np.int32(0), np.cumsum(np.bincount(tiles[keep], minlength=len(offsets)-1),
                                                       dtype=np.int32)]
        kept_ids, kept_offsets = probe["compact_ids"], probe["compact_offsets"]
        check(kept_ids.tobytes() == ids[keep].tobytes() and
              kept_offsets.tobytes() == expected_offsets.tobytes() and
              (tensor_sha(mask), tensor_sha(kept_ids), tensor_sha(kept_offsets)) ==
              (result["raw_kept_mask_sha256"], result["compact_ids_sha256"], result["compact_offsets_sha256"]),
              "Survivor order or hash differs")
        original_frame, candidate_frame = probe["original_frame"], probe["candidate_frame"]
        check(all(a.dtype == np.float32 and a.shape == shape and np.isfinite(a).all()
                  for a in (original_frame, candidate_frame)) and
              original_frame.tobytes() == candidate_frame.tobytes() == alpha["original_frame"].tobytes() and
              tensor_sha(original_frame) == result["native_frame_sha256"] == certificate["original_frame_sha256"],
              "Forward RGB bytes differ")
        check(len(mask) == result["original_cap_charged_interactions"] <= 2_000_000 and
              result["exact_rgb"] and result["all_native_omissions_in_phase372"], "Declared native gate differs")
        return dict(original_cap_charged_interactions=len(mask), native_omitted_interactions=int((~keep).sum()),
                    verified_omission_ceiling=int(permitted.sum()), active_witness_memberships_retained=int(retained_witness.sum()),
                    exact_rgb=True, native_frame_sha256=tensor_sha(original_frame),
                    audit_archive_sha256=digest(measured), **verify_timing(result))


def audit(report, parent, omit, expected_report, tree, github):
    check(digest(report) == expected_report and digest(parent) == PARENT and digest(omit) == OMISSION,
          "Supervisor report hashes differ")
    raw, prior = read(report), read(omit)
    lock = raw["lock_events"]
    check(raw["phase"] == "373" and raw["status"] == "PASS" and raw["executed_verified"] == 1 and
          raw["reused"] == 0 and [event["event"] for event in lock] == ["acquired", "owner_closed"] and
          lock[0]["pid"] == lock[1]["pid"], "Supervisor or shared lease incomplete")
    saved, = raw["workers"]
    worker, stamp = saved["result"], saved["checkpoint"]
    folder = artifacts(report)
    worker_path = folder / (saved["name"] + ".json")
    check(worker == read(worker_path) and stamp == read(worker_path.with_suffix(".checkpoint.json")) and
          digest(worker_path) == stamp["report_sha"] and digest(worker_path.with_suffix(".log")) == stamp["log_sha"] and
          stamp["manifest"] == raw["manifest"] and stamp["returncode"] == 0 and raw["matrix"] == worker["result"],
          "Worker report, manifest or log differs")
    admissions = stamp["gate"]["confirmations"]
    first, second = [datetime.fromisoformat(reading["utc"]) for reading in admissions]
    percentages = [reading["utilization_pct"] for reading in admissions]
    check(stamp["gate"]["ceiling"] == 15 and all(reading["status"] == "PASS" and
          0 <= reading["utilization_pct"] <= 15 for reading in admissions) and (second-first).total_seconds() >= 2 and
          raw["peak_admitted_pct"] == max(percentages), "GPU admission evidence differs")
    summary = raw["matrix"]
    check(not summary["projection_replayed"] and not summary["original_planner_invoked"] and
          not any(summary[key] for key in ("target_pixel_reads", "source_image_reads", "optimizer_updates")) and
          set(summary["cases"]) == set(CASES), "Unexpected work beyond fixed-list forward scope")
    results = {}
    for name in CASES:
        measured = folder / f"phase373_{name}_audit.npz"
        check(digest(measured) == worker["output_checksums"][name], "Output manifest differs")
        results[name] = verify_case(name, summary["cases"][name], prior["matrix"]["cases"][name],
                                    artifacts(parent) / f"phase368_{name}_native.npz",
                                    artifacts(omit) / f"phase372_{name}_alpha_and_frames.npz", measured)
    passed = all(row["scene_cost_gate"] for row in results.values())
    check(summary["cost_gate_all_scenes"] == passed and summary["cost_gate_ratio"] == RATIO, "Cost gate differs")
    resources = summary["resources"]
    return dict(phase=373, status="VERIFIED", supervisor_report_sha256=expected_report,
                phase368_report_sha256=PARENT, phase372_report_sha256=OMISSION,
                source_tree=tree, github_commit=github, verified_source_files=verify_sources(raw, tree),
                gpu_admission_readings=percentages, peak_mlx_allocated_bytes=max(r["allocator"]["peak"] for r in resources),
                maximum_observed_rss_bytes=max(r["allocator"]["rss"] for r in resources),
                minimum_free_memory_pct=min(r["free_pct"] for r in resources),
                cost_gate_ratio=RATIO, cost_gate_all_scenes=passed, cases=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("report", "phase368-report", "phase372-report", "out"):
        parser.add_argument("--" + field, required=True, type=Path)
    for field in ("expected-report-sha", "source-tree", "github-commit"):
        parser.add_argument("--" + field, required=True)
    args = parser.parse_args()
    proof = audit(args.report, args.phase368_report, args.phase372_report, args.expected_report_sha,
                  args.source_tree, args.github_commit)
    with args.out.open("x") as out:
        json.dump(proof, out, indent=2, sort_keys=True)
        out.write("\n")
