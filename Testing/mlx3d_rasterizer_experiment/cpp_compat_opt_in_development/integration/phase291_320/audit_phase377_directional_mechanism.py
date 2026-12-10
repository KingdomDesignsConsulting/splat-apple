"""Authenticate the single guarded paired-plan diagnostic and compare retained gradients."""
import argparse
from datetime import datetime
from hashlib import sha256
from pathlib import Path
from statistics import median

import numpy as np

from audit_phase345_347_process_outputs import HERE, check, covered_source, digest, gate, read
from qualification_common import write_report

P375_SHA = "13416e25fac0d4d7f263a83978a93c9312a8a341eb9d9ff02a9d47b7d0c106fa"
SCENES = {"kitchen": (668797, [713], 1, 310), "room": (64085, [298, 2209], 32, 37032)}
TIMERS = {
    "eligibility_and_any_fence", "ordinary_world_projection_vjp_fenced",
    "host_plan_fenced", "experimental_device_plan_fenced", "host_materialize_mask_ids_offsets",
    "host_stable_worklist", "host_plan_array_materialization", "directional_factors_and_finite_fence",
    "tile_replay_separately_fenced", "ordered_reduction_and_finite_fence",
}


def stamp(value):
    return datetime.fromisoformat(value)


def audit(path, earlier, commit, tree):
    prior = read(earlier)
    check(digest(earlier) == P375_SHA and prior["status"] == "PASS"
          and prior["matrix"]["integrated_robustness_gate"], "Prior integrated capture differs")
    original_folder = earlier.with_name(earlier.stem+"_artifacts")
    prior_checks = {entry["result"]["result"]["scene"]: entry["result"]["result"]["outputs_sha256"]
                    for entry in prior["workers"]}

    raw = read(path)
    manifest, matrix, lease = raw["manifest"], raw["matrix"], raw["lock_events"]
    folder = path.with_name(path.stem+"_artifacts")
    check(raw["phase"] == manifest["phase"] == "377" and raw["status"] == "PASS" and raw["reused"] == 0
          and raw["executed_verified"] == len(raw["workers"]) == len(manifest["jobs"]) == 1
          and read(folder/"manifest.json") == manifest and read(folder/"wheel_cache_manifest.json") == read(HERE/"wheels.json")
          and [row["event"] for row in lease] == ["acquired", "owner_closed"]
          and lease[0]["pid"] == lease[-1]["pid"], "Mechanism campaign envelope differs")
    covered_source(manifest, tree)
    entry, = raw["workers"]
    base = folder / entry["name"]
    worker, marker = read(base.with_suffix(".json")), read(base.with_suffix(".checkpoint.json"))
    result = worker["result"]
    check(worker == entry["result"] and marker == entry["checkpoint"] and marker["manifest"] == manifest
          and worker["job"] == marker["job"] == manifest["jobs"][0] and worker["status"] == "PASS"
          and worker["dependency_inventory_sha"] == raw["runtime_dependency_sha256"]
          and marker["report_sha"] == digest(base.with_suffix(".json"))
          and marker["log_sha"] == digest(base.with_suffix(".log")) and marker["returncode"] == 0
          and stamp(lease[0]["utc"]) < stamp(marker["gate"]["confirmations"][0]["utc"]) < stamp(marker["completed_utc"])
          < stamp(lease[-1]["utc"]), "Mechanism worker or serialized schedule differs")
    admitted = gate(marker)
    check(max(admitted) == raw["peak_admitted_pct"] <= 15, "Mechanism GPU admission differs")
    check(matrix["cases"] == result["cases"] and matrix["qualified_both_before_timing"] and matrix["all_exact"]
          and set(result["cases"]) == set(result["verified_before_timing"]) == set(SCENES)
          and all(result[k] == 0 for k in ("source_image_reads", "target_pixel_reads", "dev_reads",
                                         "final_reads", "optimizer_updates")), "Unexpected mechanism scope")

    cases = {}
    for scene, (count, rows, selections, visits) in SCENES.items():
        rec, pre = result["cases"][scene], result["verified_before_timing"][scene]
        check(all(rec[k] == v for k, v in pre.items())
              and (rec["raw_interactions"], rec["selected_rows"], rec["selected_interactions"],
                   rec["checked_tile_visits"]) == (count, rows, selections, visits)
              and rec["staged_directional_matches_production"] and rec["device_plan_and_directional_result_exact"]
              and rec["ordinary_baseline_matches_retained"] and rec["samples"] == 7 and rec["warmups"] == 2
              and set(rec["timings"]) == TIMERS, "Mechanism qualification or sample count changed")
        earlier_arrays = original_folder/f"phase375_{scene}_integrated_vjp.npz"
        check(digest(earlier_arrays) == prior_checks[scene], "Retained integrated gradient file differs")
        with np.load(earlier_arrays, allow_pickle=False) as archive:
            check(sha256(archive["loss_direct"].tobytes()).hexdigest() ==
                  rec["directional_gradient_sha256"] == worker["output_checksums"][scene]
                  and sha256(archive["loss_v3_means"].tobytes()).hexdigest() ==
                  rec["ordinary_gradient_sha256"], "Gradient bytes differ from authenticated Phase 375")

        for timer, times in rec["timings"].items():
            samples = times["samples_ns"]
            check(len(samples) == 7 and all(type(x) is int and x > 0 for x in samples)
                  and median(samples)/1e6 == times["median_ms"], f"Recorded {timer} median differs")
        pair_ratios = [device/host for device, host in zip(
            rec["timings"]["experimental_device_plan_fenced"]["samples_ns"],
            rec["timings"]["host_plan_fenced"]["samples_ns"], strict=True)]
        guard = rec["final_allocator"]
        check(guard["active"]+guard["cache"] <= 13*2**30, "Observed mechanism memory cap exceeded")
        cases[scene] = dict(**rec, paired_device_over_host_ratios=pair_ratios,
                            median_paired_device_over_host=median(pair_ratios))

    return dict(phase="377", status="VERIFIED", github_source_commit=commit, source_git_tree=tree,
                verified_source_files=len(manifest["scripts"]), native_report_sha256=digest(path),
                integrated_report_sha256=P375_SHA, all_gate_readings_pct=admitted,
                peak_gpu_admitted_pct=max(admitted), cases=cases)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--raw-report", type=Path, required=True)
    cli.add_argument("--integrated-report", type=Path, required=True)
    cli.add_argument("--github-commit", required=True)
    cli.add_argument("--source-tree", required=True)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    check(not args.out.exists(), "Readback output already exists")
    write_report(args.out, audit(args.raw_report, args.integrated_report, args.github_commit, args.source_tree))
