"""Reopen the two authenticated Phase 374 timing workers and recompute their paired summaries."""
import argparse
from datetime import datetime
import math
from pathlib import Path
from statistics import median

from audit_phase345_347_process_outputs import HERE, check, covered_source, digest, gate, read
from qualification_common import write_report

CAMERAS = {"ordinary": ("train-0000", [], 0), "active": ("train-0049", [713], 310)}
MODES = tuple(CAMERAS)
ARMS = ("v3", "v4")
FIELDS = {"means", "scales", "quaternions", "opacities", "sh_coeffs"}
BASELINE = "728a046c328921d4ebcc1eab718d43cc094ee74fe1127700f7aafcd836c612e8"


def level(value):
    return datetime.fromisoformat(value)


def review_measurements(result, job, checksums):
    camera, selected, visits = CAMERAS[job["mode"]]
    branch = result["selected_update"]
    signatures = result["native_signatures"]
    check(result["scope"] == "single synchronized fresh-state training update"
          and job["camera"] == result["camera"] == camera
          and result["target_sha256"] == checksums["training_target"]
          and (branch["selected_rows"], branch["directional_tile_visits"]) == (selected, visits)
          and branch["directional_interactions"] == bool(selected) and branch["exact_ordinary_fields"]
          and isinstance(branch["selected_gradient_bytes_differ"], bool)
          and (bool(selected) or not branch["selected_gradient_bytes_differ"])
          and result["warm_pairs"] == 2 and result["prepared_training_frame_reads"] == 1
          and all(result[k] == 0 for k in ("raw_source_image_reads", "dev_reads", "final_reads", "published_models")),
          "Frozen camera scope or active proof differs")
    check(set(signatures) == set(ARMS)
          and set(signatures["v3"]) == set(signatures["v4"]) == {"loss", "image", "gradients", "parameters"}
          and signatures["v3"]["loss"] == signatures["v4"]["loss"]
          and signatures["v3"]["image"] == signatures["v4"]["image"] == checksums["qualified_frame"],
          "Native parity signatures differ")
    for field in ("gradients", "parameters"):
        check(signatures["v3"][field].keys() == signatures["v4"][field].keys() == FIELDS
              and all(signatures["v3"][field][k] == signatures["v4"][field][k]
                      for k in FIELDS if not selected or k != "means"), "Other field byte hashes differ")

    samples = result["raw_pairs"]
    check(len(samples) == 7, "Unexpected number of measured pairs")
    ratios = []
    per_arm = {arm: [] for arm in ARMS}
    peak_bytes = {arm: 0 for arm in ARMS}
    rss = 0
    for index, sample in enumerate(samples):
        check(sample["pair"] == index+1 and sample["order"] == list(ARMS if index % 2 == 0 else reversed(ARMS))
              and sample["observations"].keys() == set(ARMS), "Measured alternating order differs")
        for arm in ARMS:
            step = sample["observations"][arm]
            elapsed = step["update_ns"]
            check(type(elapsed) is int and elapsed > 0, "Invalid native elapsed measurement")
            per_arm[arm].append(elapsed)
            for suffix in ("before", "after"):
                memory = step["allocator_"+suffix]
                check(set(memory) == {"active", "peak", "cache", "rss"}
                      and all(type(n) is int and n >= 0 for n in memory.values())
                      and memory["active"]+memory["cache"] <= 13*2**30 and memory["rss"] > 0,
                      "Allocator evidence differs")
                rss = max(rss, memory["rss"])
            peak_bytes[arm] = max(peak_bytes[arm], step["allocator_after"]["peak"])
        ratios.append(per_arm["v4"][-1]/per_arm["v3"][-1])

    medians = {k: median(v)/1e6 for k, v in per_arm.items()}
    check(ratios == result["paired_v4_to_v3_ratios"] and medians == result["median_update_ms"]
          and result["median_paired_ratio"] == median(ratios)
          and result["paired_ratio_range"] == [min(ratios), max(ratios)] and result["earlier_elapsed_context"] == 1.05
          and all(math.isfinite(ratio) and ratio > 0 for ratio in ratios)
          and len(result["resources"]) == 2 and all(sample["free_pct"] >= 20 for sample in result["resources"]),
          "Timing recomputation, reported range or stage resource evidence differs")
    return dict(camera=camera, selected_rows=selected, directional_tile_visits=visits,
                selected_gradient_bytes_differ=branch["selected_gradient_bytes_differ"],
                native_signatures=signatures, raw_pairs=samples, median_update_ms=medians,
                paired_v4_to_v3_ratios=ratios, median_paired_ratio=median(ratios),
                paired_ratio_range=[min(ratios), max(ratios)], peak_observed_mlx_bytes=peak_bytes,
                worker_peak_rss_bytes=rss, resources=result["resources"])


def audit(path, commit, tree):
    report = read(path)
    matrix, manifest, lease = report["matrix"], report["manifest"], report["lock_events"]
    folder = path.with_name(path.stem + "_artifacts")
    check(report["phase"] == manifest["phase"] == "374" and report["status"] == "PASS"
          and report["executed_verified"] == len(report["workers"]) == len(manifest["jobs"]) == 2
          and report["reused"] == 0 and read(folder/"manifest.json") == manifest
          and read(folder/"wheel_cache_manifest.json") == read(HERE/"wheels.json")
          and [event["event"] for event in lease] == ["acquired", "owner_closed"]
          and lease[0]["pid"] == lease[-1]["pid"], "Trial manifest or lease differs")
    covered_source(manifest, tree)
    check(matrix["measured_pairs_per_camera"] == 7 and matrix["route_repeatability"]
          and matrix["prior_limit_context"] == 1.05 and matrix["dev_reads"] == matrix["final_reads"] == 0,
          "Frozen matrix summary differs")

    previous = level(lease[0]["utc"])
    cases, admitted = [], []
    for mode, entry, job, expected in zip(MODES, report["workers"], manifest["jobs"], matrix["rows"], strict=True):
        base = folder / entry["name"]
        record, marker = read(base.with_suffix(".json")), read(base.with_suffix(".checkpoint.json"))
        check(job["mode"] == mode and job["gpu_ceiling"] == 15 and job["prior_sha256"] == BASELINE
              and record == entry["result"] and record["result"] == expected and record["job"] == job == marker["job"]
              and marker == entry["checkpoint"] and marker["manifest"] == manifest
              and marker["report_sha"] == digest(base.with_suffix(".json"))
              and marker["log_sha"] == digest(base.with_suffix(".log"))
              and record["dependency_inventory_sha"] == report["runtime_dependency_sha256"]
              and record["status"] == "PASS" and marker["returncode"] == 0, "Native worker stamp or report differs")
        admitted.extend(gate(marker))
        start, end = level(marker["gate"]["confirmations"][0]["utc"]), level(marker["completed_utc"])
        check(previous < start < end, "Guarded worker intervals overlap or are reversed")
        previous = end
        cases.append(review_measurements(record["result"], job, record["output_checksums"]))
    check(previous < level(lease[-1]["utc"]) and max(admitted) == report["peak_admitted_pct"] <= 15,
          "Guarded lease closure or admission readings differ")
    return dict(phase="374", status="VERIFIED", github_source_commit=commit, source_git_tree=tree,
                verified_source_files=len(manifest["scripts"]), native_report_sha256=digest(path),
                phase369_native_report_sha256=BASELINE, all_gate_readings_pct=admitted,
                peak_admitted_gpu_pct=max(admitted), cases=cases)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-report", type=Path, required=True)
    parser.add_argument("--github-commit", required=True)
    parser.add_argument("--source-tree", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    check(not args.out.exists(), "Readback output already exists")
    write_report(args.out, audit(args.raw_report, args.github_commit, args.source_tree))
