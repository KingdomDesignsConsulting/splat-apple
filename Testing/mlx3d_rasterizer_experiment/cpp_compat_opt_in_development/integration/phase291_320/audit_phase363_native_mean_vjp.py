"""Reopen native Phase 363 arrays and recheck references, gates, and source."""
import argparse
import json
import os
from pathlib import Path
from statistics import median
import sys

import numpy as np

from audit_phase345_347_process_outputs import check, covered_source, digest, gate, read

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from run_phase363_reduced_mean_vjp import ROW, capture_cases, capture_path, compare, control_case

SOURCE = "3f79257e60b19656b3f530da3f3746d1b007c136"
TREE = "6b3b55ff716cd1ad1fd8b3c32f9db6ebcc686d67"


def audit(report_path, capture):
    raw = read(report_path)
    folder = report_path.with_name(report_path.stem + "_artifacts")
    manifest = read(folder / "manifest.json")
    check(raw["phase"] == manifest["phase"] == "363" and raw["manifest"] == manifest and
          raw["status"] == "PASS" and raw["executed_verified"] == 1 and raw["reused"] == 0 and
          [event["event"] for event in raw["lock_events"]] == ["acquired", "owner_closed"] and
          raw["lock_events"][0]["pid"] == raw["lock_events"][1]["pid"],
          "Incomplete isolated diagnostic")
    covered_source(manifest, TREE)
    worker, = raw["workers"]
    name = worker["name"]
    output = folder / "phase363_native_outputs.npz"
    result, marker = worker["result"], worker["checkpoint"]
    check(result == read(folder / f"{name}.json") and marker == read(folder / f"{name}.checkpoint.json") and
          result["status"] == "PASS" and marker["returncode"] == 0 and
          result["job"] == marker["job"] == manifest["jobs"][0] and marker["manifest"] == manifest and
          result["dependency_inventory_sha"] == raw["runtime_dependency_sha256"] and
          marker["report_sha"] == digest(folder / f"{name}.json") and marker["log_sha"] == digest(folder / f"{name}.log") and
          result["result"] == raw["matrix"] and result["output_checksums"]["native_outputs"] ==
          raw["matrix"]["native_outputs_sha256"] == digest(output), "Native worker evidence differs")
    levels = gate(marker)
    check(max(levels) == raw["peak_admitted_pct"], "GPU admission summaries differ")
    evidence = {}
    os.environ["PHASE363_CAPTURE"] = str(capture.resolve(strict=True))
    with np.load(capture_path(), allow_pickle=False) as source, np.load(output, allow_pickle=False) as archive:
        cases = (*capture_cases(source), control_case())
        expected_names = {item[0] for item in cases}
        check(set(archive.files) == expected_names == set(raw["matrix"]["cases"]), "Native case inventory differs")
        for label, packed, _, mask, refs, full in cases:
            actual = archive[label]
            reported = raw["matrix"]["cases"][label]
            check(actual.shape == (len(packed), 4) and actual.dtype == np.float32 and np.isfinite(actual).all() and
                  actual[:, 3].tobytes() == mask.astype(np.float32).tobytes() and
                  actual[~mask, :3].tobytes() == packed[~mask, 20:23].tobytes() and
                  np.flatnonzero(mask).tolist() == list(refs) and
                  reported["selected"] == len(refs) and reported["ordinary"] == len(packed) - len(refs) and
                  reported["input_bytes"] == packed.nbytes and reported["output_bytes"] == actual.nbytes and
                  reported["exact_repeat"] and reported["normal_bytes_preserved"], "Native selection or bypass differs")
            stages = {str(row): compare(actual[row, :3], reference) for row, reference in refs.items()}
            check(all(value["passed"] for value in stages.values()) and stages == reported["stage_local"],
                  "Independent reopened stage vectors differ")
            warm = reported["warm_seconds"]
            check(len(warm) == 5 and min(warm) > 0 and reported["first_eval_seconds"] > 0, "Timing evidence differs")
            row = dict(native_stage=stages, selected=len(refs), exact_bypass_rows=len(packed) - len(refs),
                       median_warm_seconds=median(warm), first_eval_seconds=reported["first_eval_seconds"])
            if full is not None:
                fixed = compare(actual[ROW, :3], full[0])
                pure = compare(actual[ROW, :3], full[1])
                check(reported["fixed_native_input_product"] == fixed and reported["pure_fp64_product"] == pure,
                      "Fixed-forward or pure FP64 result differs")
                row.update(fixed_native_input_product=fixed, pure_fp64_product=pure)
            evidence[label] = row
    resources = raw["matrix"]["resources"]
    check(len(resources) == 2 and all(row["free_pct"] >= 20 and
          row["allocator"]["active"] + row["allocator"]["cache"] <= 13*2**30 for row in resources) and
          raw["matrix"]["raw_image_reads"] == raw["matrix"]["forward_dispatches"] == raw["matrix"]["optimizer_updates"] == 0,
          "Resource or fixed-input scope differs")
    return dict(status="VERIFIED", phase=363, report_sha256=digest(report_path),
                native_outputs_sha256=digest(output), source_commit=SOURCE, source_tree=TREE,
                verified_source_files=len(manifest["scripts"]), gpu_admission_readings=levels,
                minimum_free_memory_pct=min(row["free_pct"] for row in resources),
                peak_allocator_bytes=max(row["allocator"]["peak"] for row in resources),
                max_cached_bytes=max(row["allocator"]["cache"] for row in resources),
                observed_rss_bytes=max(row["allocator"]["rss"] for row in resources),
                cases=evidence, no_forward_or_optimizer_invocation=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("report", "capture", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    determination = audit(args.report, args.capture)
    with args.out.open("x") as stream:
        json.dump(determination, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
