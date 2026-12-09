"""Independently verify a private final pose receipt and emit aggregate evidence."""

import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import median


HERE = Path(__file__).resolve().parent
SPLIT_SHA = "9852514bfa8cad69bd78e760749eda4ad20c894e4d650803c0d8afa38f94fdaa"
MAP_SHA = "2faa1eac0b7afa11afbe827bc935bc43d35b32158142546fb5b93064c0d08311"
P331_SHA = "7f9f5e1b8b82894a7b7d352fbc6f4c653fc196406f03ddd058976af216d738df"
THRESHOLDS = dict(temporal_neighbors=24, lowe_ratio_squared=.64, max_error_px=4.,
                  min_inliers=50, min_inlier_ratio=.25, min_cells=4, min_axis_span=.15, ransac_seed=326)


def require(valid, message):
    if not valid:
        raise ValueError(message)


def digest(path):
    with path.open("rb") as stream:
        result = sha256()
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(chunk)
        return result.hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def valid_sha(value):
    return len(value) == 64 and all(char in "0123456789abcdef" for char in value)


def audit(receipt, run, selection, log):
    manifest_path = HERE / "phase328_kitchen_metadata_split.json"
    map_receipt = run / "receipt.json"
    result, manifest, mapping = map(read, (receipt, manifest_path, map_receipt))
    selection_sha = digest(selection)
    frozen_selection = read(selection)
    require(result["phase"] == 333 and result["map_phase"] == mapping["phase"] == 329
            and result["phase328_manifest_sha256"] == digest(manifest_path) == SPLIT_SHA
            and result["map_receipt_sha256"] == digest(map_receipt) == MAP_SHA
            and result["phase331_report_sha256"] == P331_SHA == frozen_selection["phase331_report_sha256"]
            and result["phase332_report_sha256"] == frozen_selection["phase332_report_sha256"]
            and valid_sha(result["phase332_report_sha256"])
            and frozen_selection["status"] == "FROZEN" and frozen_selection["phase"] == 334
            and frozen_selection["map_receipt_sha256"] == MAP_SHA
            and frozen_selection["phase328_manifest_sha256"] == SPLIT_SHA
            and frozen_selection["final_reads"] == 0
            and result["scoring_selection_sha256"] == selection_sha, "Final receipt provenance differs")
    ratios = frozen_selection["replay_elapsed_ratios"]
    require(set(ratios) == {"20402", "20403", "20404"}
            and all(math.isfinite(ratio) and ratio > 0 for ratio in ratios.values())
            and frozen_selection["replay_elapsed_limit"] == result["replay_elapsed_limit"] == 1.05
            and result["replay_elapsed_gate_pass"] is frozen_selection["replay_elapsed_gate_pass"]
            is (median(ratios.values()) <= 1.05), "Original replay gate disposition differs")
    model = run / "sparse" / "0"
    require(result["database_sha256"] == mapping["database_sha256"] == digest(run / "training.db")
            and result["map_files_sha256"] == mapping["model_files_sha256"]
            == {path.name: digest(path) for path in model.iterdir()},
            "Frozen map assets or training database changed")
    final = {row["name"] for row in manifest["views"] if row["role"] == "final"}
    poses, rejected = result["poses"], result["rejected"]
    require(len(final) == result["final_reads"] == 12 and result["dev_reads"] == 0
            and set(poses) | set(rejected) == final and not set(poses) & set(rejected)
            and result["thresholds"] == THRESHOLDS, "Final localization cohorts or gates differ")
    require(result["camera_coordinate_convention"] == "COLMAP pixel corners; W2C qvec wxyz"
            and result["map_audit"]["pair_rows"] == {"matches": 2784, "two_view_geometries": 2784}
            and result["map_audit"]["registered_images"] == 255
            and result["map_audit"]["points"] == mapping["points"]
            and all(result[key] is False for key in ("legacy_pose_or_calibration_seed", "calibration_refined",
                                                      "train_database_changed")),
            "Final-geometry audit differs")
    camera = mapping["camera"]
    qualities = []
    for name, record in {**poses, **rejected}.items():
        require(record["name"] == name and record["role"] == "final" and valid_sha(record["sha256"])
                and record["model"] == camera["model"] == "PINHOLE"
                and record["image_size"] == camera["size"] and record["intrinsics"] == camera["params"],
                "Final image or frozen calibration differs")
        if name not in poses:
            continue
        qvec, tvec = record["qvec"], record["tvec"]
        require(len(qvec) == 4 and len(tvec) == 3 and all(math.isfinite(v) for v in qvec + tvec)
                and qvec[0] >= 0 and abs(sum(v * v for v in qvec) - 1.) < 1e-8,
                "Invalid final W2C transform")
        quality = record["quality"]
        require(50 <= quality["inliers"] <= quality["matches"]
                and math.isclose(quality["inlier_ratio"], quality["inliers"] / quality["matches"])
                and .25 <= quality["inlier_ratio"] <= 1.
                and 0 <= quality["median_error_px"] <= quality["p95_error_px"] <= 4
                and 4 <= quality["occupied_cells"] <= 16 and len(quality["image_span"]) == 2
                and all(.15 <= span <= 1. for span in quality["image_span"]),
                "Final quality row does not qualify")
        qualities.append(quality)
    require(result["status"] == ("PASS" if len(poses) == 12 and not rejected else "FAIL"),
            "Final localization verdict differs")
    return dict(phase=333, status=result["status"], receipt_sha256=digest(receipt),
                localization_log_sha256=digest(log), scoring_selection_sha256=selection_sha,
                phase328_manifest_sha256=SPLIT_SHA, map_receipt_sha256=MAP_SHA, phase331_report_sha256=P331_SHA,
                phase332_report_sha256=result["phase332_report_sha256"],
                replay_elapsed_limit=result["replay_elapsed_limit"],
                replay_elapsed_gate_pass=result["replay_elapsed_gate_pass"],
                training_database_sha256=result["database_sha256"],
                accepted_poses=len(poses), rejected_poses=len(rejected), final_pixel_reads=12, dev_pixel_reads=0,
                independent_receipt_audit_pass=True, fixed_map_and_calibration=True, thresholds=THRESHOLDS,
                minimum_inliers=min((q["inliers"] for q in qualities), default=None),
                minimum_inlier_ratio=min((q["inlier_ratio"] for q in qualities), default=None),
                median_view_p95_px=median([q["p95_error_px"] for q in qualities]) if qualities else None,
                maximum_view_p95_px=max((q["p95_error_px"] for q in qualities), default=None),
                minimum_occupied_cells=min((q["occupied_cells"] for q in qualities), default=None),
                minimum_axis_span=min((min(q["image_span"]) for q in qualities), default=None),
                rejection_reasons=sorted(row["quality"].get("reason", "quality_gate") for row in rejected.values()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("receipt", "work", "scoring-selection", "log", "out"):
        parser.add_argument("--" + option, type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.receipt, args.work, args.scoring_selection, args.log)
    with args.out.open("x") as stream:
        json.dump(result, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
