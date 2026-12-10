"""Audit retained Phase 375 gradients and numerical gates without importing MLX."""
import argparse
from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from audit_phase345_347_process_outputs import HERE, check, covered_source, digest, gate, read

REPORT = "13416e25fac0d4d7f263a83978a93c9312a8a341eb9d9ff02a9d47b7d0c106fa"
TREE = "410462d50f7938cb351c303a72e5f5553ccb32ad"
COMMIT = "91abcaaa04d6825d8347929dd4488edc96aab3b5"
CAPTURE_HASH = {
    "kitchen": "09b30d3bf1bc0d7b7b9ab6b5f59804995c7bceaf043e941e82d24933c11de1a8",
    "room": "712466a6e91eb519dc0dd031b57ac33c859c7be8225a5ca96d38b7a36afffe5a",
}
ROWS = {"kitchen": [713], "room": [298, 2209]}
FIELDS = ("scales", "quaternions", "opacities", "sh_coeffs")
PROJECTED = ("means", "conics", "opacities", "colors", "covariance", "depths", "ids", "offsets")


def exact(lhs, rhs):
    return lhs.shape == rhs.shape and lhs.dtype == rhs.dtype and lhs.tobytes() == rhs.tobytes()


def scaled_ratio(output, comparison):
    reference = np.asarray(comparison["reference"], dtype=np.float64)
    errors = np.abs(output.astype(np.float64) - reference)
    ratio = float(np.max(errors / (8e-6 + 3e-4 * np.abs(reference))))
    check(np.isfinite(errors).all() and len(output) == 3 and
          np.array_equal(output.astype(np.float64), comparison["native"]) and
          ratio == comparison["max_scaled"] and bool(ratio <= 1.0) == comparison["passed"],
          "Retained gradient or tolerance arithmetic differs")
    return ratio


def compare_archives(native, retained, result):
    scene = result["scene"]
    check(all(exact(native["actual_" + field], retained[field]) for field in PROJECTED)
          and result["interactions"] == native["actual_ids"].size
          and result["exact_retained_projection_and_list"], "Native projection or ordered list differs")
    summary = {}
    for kind in ("loss", "signed"):
        case = result["cases"][kind]
        mask = native[f"{kind}_mask"]
        original, candidate = native[f"{kind}_v3_means"], native[f"{kind}_v4_means"]
        v3_rgb, v4_rgb = native[f"{kind}_v3_rgb"], native[f"{kind}_v4_rgb"]
        check(mask.dtype == np.bool_ and np.flatnonzero(mask).tolist() == case["selected_rows"] == ROWS[scene]
              and case["pullback_calls"] == 1 and case["exact_retained_directional_arguments"]
              and exact(original, retained[f"{kind}_original_world_means"]) and exact(v3_rgb, v4_rgb)
              and exact(original[~mask], candidate[~mask]) and exact(candidate[mask], native[f"{kind}_direct"][mask])
              and all(exact(native[f"{kind}_v3_{field}"], native[f"{kind}_v4_{field}"]) for field in FIELDS),
              f"Retained mask, projection or v3/v4 parity differs: {scene}/{kind}")
        rows = {}
        for row in ROWS[scene]:
            sample = case["selected"][str(row)]
            # Positions in the native tile-major list determine the audited witness tiles.
            tiles = np.searchsorted(retained["offsets"][1:], np.flatnonzero(retained["ids"] == row), side="right")
            check(tiles.tolist() == sample["witness_tiles"]
                  and int(retained["stable_ids"][row]) == sample["stable_id"]
                  and sample["fd_convergence"]["passed"], "Retained tile ordering, lineage or FD gate differs")
            fixed = scaled_ratio(candidate[row], sample["fixed_native"])
            check(fixed <= 1.0, "Integrated fixed-input directional gate failed")
            rows[str(row)] = dict(stable_id=sample["stable_id"], tile_count=len(tiles),
                                  fp64_native_input_active_pixels=sample["native_active_pixels"],
                                  original_fixed_input_ratio=scaled_ratio(original[row], sample["original_fixed_native"]),
                                  candidate_fixed_input_ratio=fixed,
                                  candidate_pure_fp64_ratio=scaled_ratio(candidate[row], sample["pure_fp64"]))
        summary[kind] = dict(by_row=rows, exact_other_fields=True, exact_unselected_means=True,
                             rgb_sha256=sha256(v4_rgb.tobytes()).hexdigest())
    return summary


def audit(report_path, capture_root):
    report = read(report_path)
    private = report_path.with_name(report_path.stem + "_artifacts")
    manifest, lock = report["manifest"], report["lock_events"]
    check(digest(report_path) == REPORT and report["status"] == "PASS"
          and report["phase"] == manifest["phase"] == "375"
          and len(report["workers"]) == report["executed_verified"] == 2 and report["reused"] == 0
          and read(private / "manifest.json") == manifest
          and read(private / "wheel_cache_manifest.json") == read(HERE / "wheels.json")
          and [event["event"] for event in lock] == ["acquired", "owner_closed"]
          and lock[0]["pid"] == lock[1]["pid"], "Campaign, source or lease identity differs")
    covered_source(manifest, TREE)
    cases, readings = {}, []
    prior = datetime.fromisoformat(lock[0]["utc"])
    for expected_scene, entry, job, matrix in zip(ROWS, report["workers"], manifest["jobs"],
                                                  report["matrix"]["cases"], strict=True):
        base = private / entry["name"]
        worker, marker = read(base.with_suffix(".json")), read(base.with_suffix(".checkpoint.json"))
        result = worker["result"]
        check(worker == entry["result"] and marker == entry["checkpoint"] and result == matrix
              and job == worker["job"] == marker["job"] and job["workload"] == result["scene"] == expected_scene
              and marker["manifest"] == manifest and worker["status"] == "PASS" and marker["returncode"] == 0
              and marker["log_sha"] == digest(base.with_suffix(".log"))
              and marker["report_sha"] == digest(base.with_suffix(".json"))
              and worker["dependency_inventory_sha"] == report["runtime_dependency_sha256"],
              "Worker, marker or frozen matrix differs")
        admission = marker["gate"]["confirmations"][0]
        complete = datetime.fromisoformat(marker["completed_utc"])
        check(prior < datetime.fromisoformat(admission["utc"]) < complete, "Worker intervals overlap")
        prior = complete
        readings.extend(gate(marker))
        native = private / f"phase375_{expected_scene}_integrated_vjp.npz"
        retained = capture_root / f"phase368_{expected_scene}_native.npz"
        check(digest(native) == result["outputs_sha256"] == worker["output_checksums"]["native_outputs"]
              and digest(retained) == CAPTURE_HASH[expected_scene] == job["capture_sha256"]
              and all(result[k] == 0 for k in ("prepared_target_pixel_reads", "raw_source_image_reads", "dev_reads",
                                                "final_reads", "optimizer_updates")), "Archive or data access differs")
        with np.load(native, allow_pickle=False) as integrated, np.load(retained, allow_pickle=False) as original:
            cases[expected_scene] = dict(archive_sha256=digest(native), interactions=result["interactions"],
                                         comparisons=compare_archives(integrated, original, result))
    check(prior < datetime.fromisoformat(lock[1]["utc"]) and max(readings) == report["peak_admitted_pct"]
          and report["matrix"]["integrated_robustness_gate"] and report["matrix"]["image_pixel_reads"] == 0,
          "Final guard or numerical acceptance differs")
    return dict(phase=375, status="VERIFIED", supervisor_report_sha256=REPORT, source_git_tree=TREE,
                source_github_commit=COMMIT, verified_source_files=len(manifest["scripts"]),
                all_admission_readings_pct=readings, peak_admitted_gpu_pct=max(readings), image_pixel_reads=0,
                optimizer_updates=0, exact_native_forward_and_unselected_gradients=True, cases=cases)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("report", type=Path)
    cli.add_argument("phase368_capture_root", type=Path)
    args = cli.parse_args()
    print(json.dumps(audit(args.report, args.phase368_capture_root), sort_keys=True, indent=2))
