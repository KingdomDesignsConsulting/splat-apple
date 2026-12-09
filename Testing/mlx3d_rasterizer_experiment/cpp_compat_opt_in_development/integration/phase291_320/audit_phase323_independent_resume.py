"""Verify Phase 323 state, admission and metric receipts without MLX or image reads."""

import argparse
from datetime import datetime
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import mean, median, quantiles

import numpy as np

from mlx_gs.training import practical_checkpoint

HERE = Path(__file__).resolve().parent
FIRST, EDIT, LAST = 601, 720, 725


def read(path):
    return json.loads(path.read_text())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def check(value, label):
    if not value:
        raise ValueError(label)


def close(a, b):
    return math.isclose(a, b, rel_tol=0, abs_tol=1e-11)


def admitted(receipt):
    gate = receipt["gate"]
    samples = gate["confirmations"]
    readings = [s["utilization_pct"] for s in samples]
    times = [datetime.fromisoformat(s["utc"]) for s in samples]
    check(len(samples) == 2 and samples == gate["attempts"][-2:] and gate["ceiling"] == 35
          and all(s["status"] == "PASS" for s in samples)
          and all(0 <= n <= 35 for n in readings)
          and (times[1] - times[0]).total_seconds() >= 2 and receipt["free_memory_pct"] >= 20,
          "Invalid hardware admission")
    return readings


def audit_edit(events, pre_ids, pre_parents, before_next):
    if not events or events[0]["outcome"] is None:
        check(len(events) <= 1, "Unexpected repeated population transaction")
        return False, pre_ids, pre_parents, before_next
    check(len(events) == 1, "Multiple population transactions")
    event = events[0]
    old = set(map(int, pre_ids))
    picked = event["clone"] + event["split"] + event["prune"]
    counts = (len(event["clone"]), len(event["split"]), len(event["prune"]))
    clone, split, prune = counts
    child_ids = list(range(before_next, before_next + clone + 2*split))
    parent_ids = event["clone"] + [i for parent in event["split"] for i in (parent, parent)]
    survivor_mask = ~np.isin(pre_ids, event["split"] + event["prune"])
    next_id = before_next + len(child_ids)
    remaining_ids = np.r_[pre_ids[survivor_mask], np.array(child_ids, np.int64)]
    remaining_parents = np.r_[pre_parents[survivor_mask], np.array(parent_ids, np.int64)]
    check(picked and len(set(picked)) == len(picked) and set(picked) <= old
          and event["children"] == child_ids and event["parents"] == parent_ids,
          "Invalid independently enumerated edit lineage")
    check(event["outcome"] == dict(step=EDIT, before=len(pre_ids), after=len(remaining_ids),
                                  cloned=clone, split=split, pruned=prune, next_id=next_id),
          "Edit summary differs from ordered edit IDs")
    check(set(event["moments_exact"]) == set(practical_checkpoint.FIELDS),
          "Incomplete survivor and child moment diagnostics")
    passed = (event["lineage_exact"] and event["next_id_exact"] and event["reset_exact"] and
              all(event["moments_exact"].values()))
    return passed, remaining_ids, remaining_parents, next_id


def discrete_hash(ids, parents):
    # run_phase192 digest_arrays includes metadata and little-endian raw bytes.
    h = sha256()
    for value in (ids, parents):
        data = np.ascontiguousarray(value)
        h.update(repr((data.shape, data.dtype.str)).encode())
        h.update(data.tobytes())
    return h.hexdigest()


def saved_pair(file, mode, row, identity):
    saved = []
    for step, key in ((EDIT - 1, "before"), (LAST, "after")):
        checkpoint = file.with_suffix(f".{mode}.step{step}.private.splat")
        marker = digest(checkpoint)
        check(marker == row[f"checkpoint_{key}_sha256"], "Arm checkpoint SHA mismatch")
        header, arrays = practical_checkpoint.load(checkpoint, identity)
        check(header["steps"] == step and 128 <= header["population"] <= 6144, "Arm checkpoint bounds differ")
        saved.append((header["runtime"], arrays))
    return saved


def resources(samples, allocators):
    check(all(s["thermal"] and not any(w in s["thermal"].lower() for w in ("critical", "severe"))
              and s["free_pct"] >= 20 for s in samples), "Free memory or thermal sample departed guard")
    allocators = [s["allocator"] for s in samples] + allocators
    active_cache = max(s["active"] + s["cache"] for s in allocators)
    check(0 <= active_cache <= 13*2**30, "Allocator cap exceeded")
    return dict(min_free_pct=min(s["free_pct"] for s in samples), max_live_cache=active_cache,
                peak_mlx=max(a["peak"] for a in allocators), peak_rss=max(a["rss"] for a in allocators))


def arm_review(report, mode, row, identity, train, dev):
    prefix, continuation, dev_metrics = (row[k] for k in ("prefix", "continuation", "development"))
    check([s["step"] for s in prefix] == list(range(FIRST, EDIT)) and
          [s["view"] for s in prefix] == train[:EDIT - FIRST], "Prefix itinerary differs")
    check([s["step"] for s in continuation] == list(range(EDIT, LAST + 1)), "Continuation steps differ")
    check([s["after_step"] for s in row["resources"]] ==
          [600, *range(610, 720, 10), 719, *range(720, 726), 725], "Resource samples incomplete")
    check(all(s["seconds"] > 0 and math.isfinite(s["seconds"]) and math.isfinite(s["loss"]) for s in prefix)
          and row["initial_restore_exact"], "Invalid training step or initial checkpoint comparison")
    sustained = [s["seconds"] for s in prefix[5:]]
    check(row["sustained_steps"] == len(sustained) == 114 and close(median(sustained), row["median_seconds"]) and
          close(quantiles(sustained, n=20, method="inclusive")[-1], row["p95_seconds"]), "Timing summary differs")
    check([v["view"] for v in dev_metrics["views"]] == dev, "Development cohort differs")
    check(all(close(mean(v[k] for v in dev_metrics["views"]), dev_metrics[k]) for k in ("psnr", "ssim")),
          "Development metric averages differ")

    (old_runtime, old), (new_runtime, new) = saved_pair(report, mode, row, identity)
    check(old_runtime["sampler_order"] == new_runtime["sampler_order"] == list(range(255))
          and old_runtime["seed"] == new_runtime["seed"] and old_runtime["policy"] == new_runtime["policy"],
          "Checkpoint runtime contract differs")
    first = continuation[0]
    live_pass, live_ids, live_parents, live_next = audit_edit(
        first["events_live"], old["ids"], old["parents"], old_runtime["next_id"])
    restored_pass, restored_ids, restored_parents, _ = audit_edit(
        first["events_restored"], old["ids"], old["parents"], old_runtime["next_id"])
    check(np.array_equal(live_ids, new["ids"]) and np.array_equal(live_parents, new["parents"])
          and new_runtime["next_id"] == live_next and
          new_runtime["edits"] == old_runtime["edits"] + bool(first["events_live"] and first["events_live"][0]["outcome"]),
          "Final live checkpoint IDs, parents or counters differ")
    live_identity = discrete_hash(live_ids, live_parents)
    restored_identity = discrete_hash(restored_ids, restored_parents)
    outcomes = []
    allocators = [s["memory"] for s in prefix]
    for i, frame in enumerate(continuation):
        step = frame["step"]
        view = train[step - FIRST]
        check(frame["live_ids_sha256"] == live_identity and frame["restored_ids_sha256"] == restored_identity
              and (i == 0 or (not frame["events_live"] and not frame["events_restored"])),
              "Continuation ID hashes or unexpected edits differ")
        for key in ("live", "restored"):
            step_record = frame[key]
            check(step_record["view"] == view and step_record["step"] == step and step_record["seconds"] > 0 and
                  math.isfinite(step_record["loss"]) and math.isfinite(step_record["seconds"]),
                  "Invalid continuation step report")
            allocators.append(step_record["memory"])
        cmp = frame["comparison"]
        aligned = bool(np.array_equal(live_ids, restored_ids))
        check(cmp["aligned"] == aligned and len(cmp["deltas"]) == (24 if aligned else 0),
              "Comparison axis does not follow exact IDs")
        failed = {name: data for name, data in cmp["deltas"].items() if data["violations"]}
        check(cmp["close"] == (cmp["discrete_exact"] and not failed), "Continuation threshold summary differs")
        outcomes.append(dict(step=step, view=view, rgb_exact=frame["rgb_exact"],
                             discrete_exact=cmp["discrete_exact"], passed=cmp["close"],
                             violating_fields=failed, max_state_delta=max(
                                 (v["max_abs"] for v in cmp["deltas"].values()), default=None)))
    scheduled = bool(first["events_live"] and first["events_live"][0]["outcome"] is not None)
    # A matching nonempty live edit is inherent when both ordered event receipts agree.
    passing = (scheduled and live_pass and restored_pass and first["rgb_exact"] and
               first["events_live"] == first["events_restored"] and all(v["passed"] for v in outcomes))
    check(passing == row["contract_pass"] and scheduled == row["scheduled_edit"],
          "Arm disposition differs")
    return dict(contract_pass=passing, continuation=outcomes, edit=first["events_live"],
                median_seconds=row["median_seconds"], p95_seconds=row["p95_seconds"],
                development=dict(psnr=dev_metrics["psnr"], ssim=dev_metrics["ssim"]),
                resource=resources(row["resources"], allocators),
                checkpoint_hashes={k: row[f"checkpoint_{k}_sha256"] for k in ("before", "after")})


def audit(path):
    raw = read(path)
    check(raw["phase"] == "323" and raw["status"] == "PASS" and raw["reused"] == 0
          and raw["executed_verified"] == len(raw["workers"]) == 3, "Expected three fresh terminal workers")
    directory = path.with_name(path.stem + "_artifacts")
    manifest = raw["manifest"]
    check(read(directory/"manifest.json") == manifest and all(digest(HERE.parent/name) == sha
          for name, sha in manifest["scripts"].items()), "Manifest source identity differs")
    check(read(directory/"wheel_cache_manifest.json") == read(HERE/"wheels.json"), "Pinned wheel inventory differs")
    lock = raw["lock_events"]
    check([e["event"] for e in lock] == ["acquired", "owner_closed"] and lock[0]["pid"] == lock[1]["pid"],
          "Lease endpoints mismatch")
    views = read(HERE/"bonsai_protocol.json")["views"]
    train = sorted(v["name"] for v in views if v["role"] == "train")[90:215]
    dev = sorted(v["name"] for v in views if v["role"] == "dev")
    scope = read(HERE/"phase295_review/physical_audit.json")["workers"]
    results = []
    matrix = []
    for index, parent in enumerate(raw["workers"]):
        seed = 20402 + index
        name = parent["name"]
        report, receipt, log = (directory/(name+suffix) for suffix in (".json", ".checkpoint.json", ".log"))
        row, marker = read(report), read(receipt)
        job = row["job"]
        check(parent["result"] == row and parent["checkpoint"] == marker and
              row["status"] == "PASS" and marker["returncode"] == 0 and
              marker["job"] == job == manifest["jobs"][index] and job["seed"] == seed and
              marker["manifest"] == manifest and row["dependency_inventory_sha"] == raw["runtime_dependency_sha256"]
              and digest(report) == marker["report_sha"] and digest(log) == marker["log_sha"],
              "Worker receipt binding differs")
        result = row["result"]
        check(sha256(json.dumps(result, sort_keys=True, allow_nan=False).encode()).hexdigest() ==
              row["output_checksums"]["metrics"] and job["hashes"] == scope[index]["hashes"],
              "Metrics receipt or original checkpoint binding differs")
        baseline_dir = path.parent/"phase295-20261208-215834_artifacts"
        endpoint = baseline_dir/f"real_bonsai_4096x256x192_{index}_dynamic-frozen.endpoint.json"
        check(digest(endpoint) == job["hashes"]["endpoint"], "Original endpoint differs")
        identity = read(endpoint)["identity"]
        arms = {mode: arm_review(report, mode, arm, identity, train, dev) for mode, arm in result["arms"].items()}
        for mode, arm in arms.items():
            for k,v in arm["checkpoint_hashes"].items():
                check(row["output_checksums"][mode + "_" + k] == v, "Checkpoint output digest differs")
        ratio = arms["candidate"]["median_seconds"] / arms["control"]["median_seconds"]
        psnr = arms["candidate"]["development"]["psnr"] - arms["control"]["development"]["psnr"]
        check(close(ratio, result["timing_ratio"]), "Candidate timing ratio differs")
        matrix.append(dict(seed=seed, candidate=arms["candidate"]["contract_pass"],
                           control=arms["control"]["contract_pass"], timing_ratio=ratio, psnr_delta=psnr))
        results.append(dict(seed=seed, report_sha256=digest(report), log_sha256=digest(log),
                            marker_sha256=digest(receipt), admitted_gpu_pct=admitted(marker),
                            admitted_free_pct=marker["free_memory_pct"], original_checkpoint_sha256=job["hashes"]["checkpoint"],
                            arm_order=job["arm_order"], arms=arms))
    summary = dict(candidates_pass=all(v["candidate"] for v in matrix),
                   controls_pass=all(v["control"] for v in matrix), seeds=matrix)
    check(summary == raw["matrix"], "Matrix disposition differs")
    return dict(phase="323", report_sha256=digest(path), verified_source_count=len(manifest["scripts"]),
                isolated_dependency_sha256=raw["runtime_dependency_sha256"], matrix=summary, workers=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    print(json.dumps(audit(parser.parse_args().report), indent=2, allow_nan=False))
