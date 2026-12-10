"""Reopen both Phase 379 native arms and verify archived VJP comparisons."""
import argparse
from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
sys.path.insert(0, str(HERE.parent))
from run_phase379_compact_directional_vjp import FIELDS, KINDS, SELECTED, jobs, source_case

CHANNELS = ("rgb", *FIELDS)


def check(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def git_source(tree, path):
    return subprocess.check_output(["git", "-C", str(ROOT), "--no-replace-objects", "show", f"{tree}:{path}"])


def differences(left, right):
    check(left.dtype == right.dtype == np.float32 and left.shape == right.shape, "Invalid output arrays")
    count = int(np.count_nonzero(left.view(np.uint32) != right.view(np.uint32)))
    finite = bool(np.isfinite(left).all() and np.isfinite(right).all())
    return dict(exact=left.tobytes() == right.tobytes(), changed_float32_elements=count, finite=finite,
                max_abs=float(np.amax(np.abs(np.subtract(left, right, dtype=np.float64)))) if finite else None)


def scene_evidence(report, saved):
    base = report.with_name(report.stem + "_artifacts") / saved["name"]
    stamp, worker = saved["checkpoint"], saved["result"]
    job, actual = worker["job"], worker["result"]
    scene = job["workload"]
    worker_path = base.with_suffix(".json")
    evidence = base.parent / f"phase379_{scene}_v4_compact_vjp.npz"
    check(worker == read(worker_path) and stamp == read(base.with_suffix(".checkpoint.json")) and
          digest(worker_path) == stamp["report_sha"] and digest(base.with_suffix(".log")) == stamp["log_sha"] and
          stamp["job"] == job and stamp["returncode"] == 0 and
          digest(evidence) == actual["outputs_sha256"] == worker["output_checksums"]["native_outputs"],
          "Scene checkpoint or archive differs")
    gate = stamp["gate"]["confirmations"]
    start, end = [datetime.fromisoformat(event["utc"]) for event in gate]
    levels = [event["utilization_pct"] for event in gate]
    check(stamp["gate"]["ceiling"] == 15 and all(entry["status"] == "PASS" for entry in gate) and
          all(0 <= level <= 15 for level in levels) and (end-start).total_seconds() >= 2,
          "Shared GPU policy differs")
    proof, _, native_archive, _, _ = source_case(scene)
    check(actual["source"] == proof and actual["prepared_target_pixel_reads"] == actual["raw_source_image_reads"] ==
          actual["optimizer_updates"] == 0, "Scene scope differs")
    audited = {}
    with np.load(evidence, allow_pickle=False) as arrays, np.load(native_archive, allow_pickle=False) as retained:
        for kind in KINDS:
            observed = actual["cases"][kind]
            checks, baseline = {}, {}
            for name in CHANNELS:
                original = arrays[f"{kind}_original_{name}"]
                candidate = arrays[f"{kind}_compact_{name}"]
                exact = differences(original, candidate)
                checks[name] = exact
                baseline[name] = original.tobytes() == retained[f"{kind}_v4_{name}"].tobytes()
            check(observed["comparisons"] == checks and observed["exact_phase375_baseline"] == baseline,
                  "Gradient or RGB summaries differ from archives")
            direct_pass = True
            for arm, run in observed["runs"].items():
                if run["pullbacks"] != 1:
                    check(f"{kind}_{arm}_mask" not in arrays.files, "Unexpected pullback archive")
                    direct_pass = False
                    continue
                mask, direct = [arrays[f"{kind}_{arm}_{name}"] for name in ("mask", "direct")]
                direct_match = direct.tobytes() == retained[f"{kind}_direct"].tobytes()
                check(mask.dtype == np.bool_ and list(np.flatnonzero(mask)) == run["selected_rows"] and
                      (mask.tobytes() == retained[f"{kind}_mask"].tobytes()) == run["exact_retained_mask"] and
                      (arrays[f"{kind}_{arm}_means"][mask].tobytes() == direct[mask].tobytes())
                      == run["exact_selected_means_from_pullback"] and direct_match == run["exact_retained_direct"],
                      "Selected-row archive differs")
                direct_pass &= direct_match
            wiring = all(run["planners"] == run["pullbacks"] == 1 and run["selected_rows"] == SELECTED[scene] and
                         run["exact_original_plan"] and run["exact_replay_list"] and run["exact_replay_upstream"] and
                         run["exact_retained_mask"] and run["exact_selected_means_from_pullback"]
                         for run in observed["runs"].values())
            accepted = wiring and all(baseline.values()) and direct_pass and all(
                result["exact"] and result["finite"] for result in checks.values())
            check(wiring == observed["wiring_pass"] and accepted == observed["accepted"], "Gate differs from evidence")
            audited[kind] = dict(comparisons=checks, exact_phase375_baseline=baseline,
                                 exact_selected_direct=direct_pass, wiring_pass=wiring, accepted=accepted)
    scenario_pass = all(case["accepted"] for case in audited.values())
    check(actual["accepted"] == scenario_pass, "Scene gate differs")
    return job, actual, dict(cases=audited, gpu_readings=levels, output_arrays_sha256=digest(evidence),
                             original_interactions=proof["original_interactions"],
                             compact_interactions=proof["compact_interactions"], accepted=scenario_pass)


def audit(report, expected, tree, github):
    check(digest(report) == expected, "Supervisor report differs")
    raw = read(report)
    events = raw["lock_events"]
    check(raw["phase"] == "379" and raw["status"] == "PASS" and raw["executed_verified"] == 2 and
          raw["reused"] == 0 and [e["event"] for e in events] == ["acquired", "owner_closed"] and
          events[0]["pid"] == events[1]["pid"], "Supervisor health or lease chronology differs")
    saved_works = raw["workers"]
    check(all(saved["checkpoint"]["manifest"] == raw["manifest"] for saved in saved_works),
          "Worker source manifest differs")
    expected_jobs, evidence, results = jobs("379"), {}, []
    for saved in saved_works:
        job, result, details = scene_evidence(report, saved)
        check(job in expected_jobs and job["workload"] not in evidence, "Unplanned or repeated scene")
        evidence[job["workload"]] = details
        results.append(result)
    budget = all(item["accepted"] for item in evidence.values())
    check(raw["matrix"] == dict(cases=results, exact_v4_rgb_and_pullback_gate=budget, timing_claim=False,
                                image_pixel_reads=0, optimizer_updates=0), "Supervisor summary differs")
    check(raw["peak_admitted_pct"] == max(value for item in evidence.values() for value in item["gpu_readings"]),
          "GPU admission aggregate differs")
    sources = raw["manifest"]["scripts"]
    for name, checksum in sources.items():
        path = (HERE.parent / name).resolve().relative_to(ROOT)
        check(sha256(git_source(tree, path)).hexdigest() == checksum, f"Frozen source differs: {path}")
    return dict(phase=379, status="VERIFIED", github_commit=github, source_tree=tree, verified_source_files=len(sources),
                report_sha256=expected, cases=evidence, exact_v4_rgb_and_pullback_gate=budget, timing_claim=False,
                image_pixel_reads=0, optimizer_updates=0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("report", "out"):
        parser.add_argument("--" + field, type=Path, required=True)
    for field in ("expected-report-sha", "source-tree", "github-commit"):
        parser.add_argument("--" + field, required=True)
    args = parser.parse_args()
    outcome = audit(args.report, args.expected_report_sha, args.source_tree, args.github_commit)
    with args.out.open("x") as handle:
        json.dump(outcome, handle, indent=2, sort_keys=True)
        handle.write("\n")
