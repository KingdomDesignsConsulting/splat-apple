"""Audit complete successor receipts and emit source-safe evidence."""
import argparse
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text())


def check(condition, detail):
    if not condition:
        raise ValueError(detail)


def admitted(marker):
    gate = marker["gate"]
    samples = gate["confirmations"]
    pct = [r["utilization_pct"] for r in samples]
    times = [datetime.fromisoformat(r["utc"]) for r in samples]
    check(len(samples) == 2 and samples == gate["attempts"][-2:] and gate["ceiling"] == 35 and
          all(s["status"] == "PASS" for s in samples) and all(0 <= p <= 35 for p in pct) and
          (times[1] - times[0]).total_seconds() >= 2 and marker["free_memory_pct"] >= 20,
          "GPU or system memory admission differs")
    return pct


def resources(observations, allocators=()):
    check(observations and all(o["free_pct"] >= 20 and o["thermal"] and
          not any(word in o["thermal"].lower() for word in ("critical", "severe")) for o in observations),
          "Observed free memory or thermal status outside guard")
    memory = [o["allocator"] for o in observations] + list(allocators)
    live_plus_cache = max(m["active"] + m["cache"] for m in memory)
    check(0 <= live_plus_cache <= 13 * 2**30, "Observed allocation exceeds guard")
    return dict(min_free_pct=min(o["free_pct"] for o in observations),
                max_live_plus_cache=live_plus_cache, peak_mlx=max(m["peak"] for m in memory),
                peak_rss=max(m["rss"] for m in memory))


def recovery_metrics(job, result):
    def verify_pair(steps, live=False):
        check(len(steps) == job["steps"] and [s["step"] for s in steps] == list(range(601, 601+len(steps))),
              "Unexpected continuation sample sequence")
        observations.extend(s["before"] for s in steps)
        allocations.extend(s["memory"] for s in steps)
        readings = []
        for index, row in enumerate(steps):
            state, gradient = row["state_differences"], row["gradient_differences"]
            check(len(state) == 24 and len(gradient) == 5, "Incomplete state readback")
            check(all(len(row[key]) == 2 and all(math.isfinite(x) for x in row[key])
                      for key in ("loss", "seconds")), "Invalid loss or time")
            check(all(v["max_abs"] >= 0 and math.isfinite(v["max_abs"]) and
                      type(v["violations"]) is int and v["violations"] >= 0
                      for v in [*state.values(), *gradient.values()]), "Invalid gradient or state delta")
            rgb_required = index == 0 or (live and index == 1)
            bad = {field: d for field, d in state.items() if d["violations"]}
            ok = not bad and (not rgb_required or row["rgb_exact"])
            check(ok == row["state_pass"], "Step qualification differs")
            readings.append(dict(step=row["step"], view=row["view"], rgb_exact=row["rgb_exact"],
                                 state_pass=ok, violating_fields=bad,
                                 largest_state_difference=max(v["max_abs"] for v in state.values()),
                                 largest_gradient_difference=max(v["max_abs"] for v in gradient.values())))
        return readings

    observations = list(result["resources"])
    allocations = []
    timings = {}
    arms = {}
    for name in ("baseline", "candidate"):
        arm = result["arms"][name]
        pairs = arm["pairs"]
        check(len(pairs) == job["pairs"], "Incomplete restore pairs")
        verified = [verify_pair(pair) for pair in pairs]
        timings[name] = median(t for pair in pairs[1:] for t in pair[0]["seconds"])
        check(timings[name] == arm["first_step_median_seconds"] > 0, "Timing aggregation differs")
        arms[name] = verified
    live = result["live_restored"]
    check((live is None) == (job["mode"] in ("287", "296")), "Live/restore cohort changed")
    live = verify_pair(live, live=True) if live else None
    for row in result["interactions"]:
        check(0 <= row["interactions"] <= 2_000_000, "Observed interactions exceed guard")
    expected_views = [r["view"] for r in result["interactions"]]
    check([r["view"] for r in result["initial_forward"]] == expected_views and
          all([r["view"] for r in steps] == expected_views for cases in arms.values() for steps in cases),
          "Sampler or forward cohort differs")
    forward = all(r["bitwise"] for r in result["initial_forward"])
    baseline = all(r["state_pass"] for pair in arms["baseline"] for r in pair)
    candidate = forward and all(r["state_pass"] for pair in arms["candidate"] for r in pair)
    candidate = candidate and (live is None or all(r["state_pass"] for r in live))
    ratio = timings["candidate"] / timings["baseline"]
    check((candidate, baseline, ratio) == (result["candidate_state_pass"], result["baseline_state_pass"],
                                          result["timing_ratio"]), "Worker matrix estimates differ")
    return dict(mode=job["mode"], candidate=candidate, baseline=baseline, timing_ratio=ratio,
                first_step_median_seconds=timings, initial_forward_bitwise=forward,
                interactions=result["interactions"], arms=arms, live_restored=live,
                resources=resources(observations, allocations))


def evidence_for(phase, job, result):
    if phase == "321" and job["kind"] == "real":
        return recovery_metrics(job, result)
    if phase == "321":
        contract = result["contract"]
        check(len(contract["cases"]) == 5 and bool(contract["contract_pass"]) ==
              all(r["contract_pass"] for r in contract["cases"]), "Synthetic gradient aggregate differs")
        return dict(signed_vjp=contract, resources=resources(result["resources"]))
    synt = result["synthetic"]
    rows = synt["rows"]
    retained = result["retained"]
    check(len(rows) == 4 and len(retained) == 2, "Missing planner fixtures")
    for row in rows:
        side_check = all(value["passed"] for arm in row["oracle_comparisons"].values() for value in arm.values())
        match = row["old_ids"] == row["corrected_ids"]
        ok = row["plans_match"] and row["bitwise_rgb_equal"] == match and side_check
        check(ok == row["passed"], "Synthetic planner verdict differs")
    for row in retained:
        check(row["passed"] == (row["old_capture_match"] and row["corrected_order_matches_reference"] and
                                row["planner_lists_equal"] and row["captured_rgb_bitwise"] and
                                row["interaction_counts"]["saturated_interactions"] == 0),
              "Retained planner verdict differs")
    expected = synt["cap_pass"] and synt["empty_pass"] and all(r["passed"] for r in rows + retained)
    check(expected == result["contract_pass"], "Planner contract aggregate differs")
    return dict(synthetic=synt, retained=retained, contract_pass=expected,
                resources=resources(result["resources"]))


def audit(path):
    raw = read(path)
    phase = raw["phase"]
    worker_count = {"321": 4, "322": 1}[phase]
    check(raw["status"] == "PASS" and raw["executed_verified"] == worker_count and
          raw["reused"] == 0 and len(raw["workers"]) == worker_count, "Incomplete physical matrix")
    directory = path.with_name(path.stem + "_artifacts")
    manifest = raw["manifest"]
    check(manifest == read(directory / "manifest.json"), "Manifest differs")
    for name, sha in manifest["scripts"].items():
        check(digest(HERE.parent / name) == sha, "Source differs: " + name)
    check(read(directory / "wheel_cache_manifest.json") == read(HERE / "wheels.json"),
          "Exact wheels differ")
    receipts = []
    for i, parent in enumerate(raw["workers"]):
        name = parent["name"]
        data = directory / (name + ".json")
        marker = directory / (name + ".checkpoint.json")
        log = directory / (name + ".log")
        job = manifest["jobs"][i]
        w, m = read(data), read(marker)
        check(w == parent["result"] and m == parent["checkpoint"] and
              w["job"] == m["job"] == job and m["manifest"] == manifest and
              w["status"] == "PASS" and m["returncode"] == 0, "Worker identity differs")
        check(digest(data) == m["report_sha"] and digest(log) == m["log_sha"], "Raw receipt hash differs")
        check(w["dependency_inventory_sha"] == raw["runtime_dependency_sha256"], "Worker dependency differs")
        payload = json.dumps(w["result"], sort_keys=True, allow_nan=False).encode()
        check(hashlib.sha256(payload).hexdigest() == w["output_checksums"]["metrics"], "Metrics hash differs")
        receipts.append(dict(job=job, worker_sha256=digest(data), marker_sha256=digest(marker),
                             log_sha256=digest(log), admitted_gpu_pct=admitted(m),
                             admitted_free_pct=m["free_memory_pct"], result=evidence_for(phase, job, w["result"])))
    scored = [r["result"] for r in receipts]
    if phase == "321":
        contract = scored[0]["signed_vjp"]["contract_pass"]
        recovery = [{k:r[k] for k in ("mode", "candidate", "baseline", "timing_ratio")} for r in scored[1:]]
        recovery_pass = all(r["candidate"] for r in recovery)
        expected = dict(signed_vjp_pass=contract, recovery=recovery, recovery_pass=recovery_pass,
                        qualified=contract and recovery_pass)
    else:
        expected = dict(qualified=scored[0]["contract_pass"])
    check(raw["matrix"] == expected, "Supervisor matrix differs")
    return dict(phase=phase, report_sha256=digest(path), manifest_sha256=digest(directory / "manifest.json"),
                dependency_inventory_sha256=raw["runtime_dependency_sha256"],
                fresh_workers=worker_count, reused_workers=0, matrix=expected, workers=receipts,
                source_sha256=manifest["scripts"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    print(json.dumps(audit(parser.parse_args().report), indent=2, allow_nan=False))
