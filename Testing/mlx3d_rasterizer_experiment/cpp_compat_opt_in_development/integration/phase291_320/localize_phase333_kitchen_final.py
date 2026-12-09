"""Localize only the sealed Kitchen final cohort against the fixed train map."""

import argparse
from contextlib import closing
import json
import math
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory

import localize_phase330_kitchen_dev as development

shared = development.shared
map_builder = development.map_builder
PHASE = 333
FINAL_COUNT = 12
ELAPSED_LIMIT = 1.05
SPLIT_SHA = development.SPLIT_SHA
MAP_RECEIPT_SHA = "2faa1eac0b7afa11afbe827bc935bc43d35b32158142546fb5b93064c0d08311"
P331_REPORT_SHA = "7f9f5e1b8b82894a7b7d352fbc6f4c653fc196406f03ddd058976af216d738df"
P331_AUDIT_SHA = "b87769f88928baa348bf01bb9468d56cbf007e64e02a5515a8ae959b534381fb"
P330_SOURCE_SHA = "a0ad843dd2acd877e76372c4ab3ba3b502e6b49c386c8c645f2308abd17ac462"
P329_SOURCE_SHA = "d32c5e95d89164b5fe38d810cf9df0701c8217f21a106d1bf737355529a17050"


def raw_sha(value):
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def verify_selection(path, digest):
    shared.require(path.is_file() and not path.is_symlink() and shared.digest(path) == digest,
                   "The scoring selection must be frozen before final localization")
    selection = shared.read(path)
    audit = Path(__file__).with_name("phase331_kitchen_three_arm_readback.json")
    shared.require(shared.digest(audit) == P331_AUDIT_SHA, "Frozen Phase 331 qualification differs")
    review = shared.read(audit)
    budget_by_seed = {str(row["seed"]): row["common_seconds"] for row in review["screen"]["contrasts"]["combined"]}
    shared.require(selection["phase"] == 334 and selection["status"] == "FROZEN" and selection["final_reads"] == 0
                   and selection["phase328_manifest_sha256"] == SPLIT_SHA
                   and selection["phase331_report_sha256"] == P331_REPORT_SHA == review["report_sha256"]
                   and selection["phase331_inputset_sha256"] == review["inputset_sha256"]
                   and selection["map_receipt_sha256"] == MAP_RECEIPT_SHA == review["map_receipt_sha256"]
                   and raw_sha(selection["phase332_report_sha256"]) and selection["budgets"] == budget_by_seed,
                   "Scoring selection does not bind the nominated Kitchen experiment")
    ratios = selection["replay_elapsed_ratios"]
    shared.require(ratios.keys() == budget_by_seed.keys()
                   and all(isinstance(value, (int, float)) and math.isfinite(value) and value > 0
                           for value in ratios.values())
                   and selection["replay_elapsed_limit"] == ELAPSED_LIMIT
                   and selection["replay_elapsed_gate_pass"] is (median(ratios.values()) <= ELAPSED_LIMIT),
                   "Frozen replay elapsed-ratio verdict differs")
    modes = {"original-filename", "derivative-shuffle"}
    selected = selection["snapshots"]
    expected = {(int(seed), mode, evaluation) for seed in budget_by_seed for mode in modes
                for evaluation in ("endpoint", "matched-time")}
    shared.require(len(selected) == len(expected) == 12
                   and {(row["seed"], row["mode"], row["evaluation"]) for row in selected} == expected,
                   "The frozen scoring roster must contain exactly twelve selected snapshots")
    endpoints = {(row["seed"], row["mode"]): row["checkpoint_sha256"] for row in review["workers"]}
    for row in selected:
        elapsed = row["observed_seconds"]
        shared.require(all(raw_sha(row[key]) for key in ("checkpoint_sha256", "state_sha256", "identity"))
                       and isinstance(elapsed, (int, float)) and math.isfinite(elapsed)
                       and ((row["step"] == 0 and elapsed == 0) or elapsed > 0),
                       "Invalid frozen scoring snapshot identity")
        if row["evaluation"] == "endpoint":
            shared.require(row["source_phase"] == 331 and row["step"] == 600
                           and row["checkpoint_sha256"] == endpoints[row["seed"], row["mode"]],
                           "Frozen endpoint is not the nominated checkpoint")
        else:
            shared.require(row["source_phase"] == 332 and row["step"] in range(0, 601, 60)
                           and (row["step"] != 0 or elapsed == 0)
                           and elapsed <= budget_by_seed[str(row["seed"])],
                           "Frozen replay snapshot exceeds its common budget")
    return selection


def build(root, images, manifest, wheel, selection, selection_sha):
    scoring = verify_selection(selection, selection_sha)
    development.authenticate_pycolmap(wheel)
    source_pins = (
        (Path(development.__file__), P330_SOURCE_SHA),
        (Path(shared.__file__), development.P326_LOCALIZER_SHA),
        (Path(map_builder.__file__), P329_SOURCE_SHA),
        (Path(map_builder.shared.__file__), map_builder.ORIGINAL_SHA256),
    )
    shared.require(shared.pycolmap.__version__ == "3.13.0"
                   and all(shared.digest(path) == digest for path, digest in source_pins),
                   "A fixed-map localization source differs from its frozen identity")
    positions, train, dev, receipt, model, db = development.frozen_inputs(root, manifest, MAP_RECEIPT_SHA)
    final = [row["name"] for row in shared.read(manifest)["views"] if row["role"] == "final"]
    shared.require(len(final) == len(set(final)) == FINAL_COUNT
                   and set(final).isdisjoint(train + dev), "Final cohort differs from the frozen split")
    shared.require(images.name == "images_2" and images.parent.name == "kitchen"
                   and images.is_dir() and not images.is_symlink() and not images.parent.is_symlink(),
                   "Wrong authorized Kitchen image variant")
    with closing(shared.open_db(db)):
        graph = map_builder.audit_graph(db, train, (*map_builder.QUADRATIC_GAPS, *map_builder.EXTRA_GAPS))
    shared.require(graph == receipt["database_inventory"], "Frozen Kitchen pair inventory differs")
    reconstruction = shared.pycolmap.Reconstruction(str(model))
    by_name = {image.name: image for image in reconstruction.images.values()}
    poses, rejected = {}, {}
    with closing(shared.open_db(db)) as train_db, TemporaryDirectory(prefix="phase333-kitchen-final-") as working:
        camera, audit = shared.audit_geometry(reconstruction, train_db, train, receipt["camera"])
        shared.require(audit["pair_rows"] == {"matches": 2784, "two_view_geometries": 2784}
                       and audit["points"] == receipt["points"], "Kitchen map geometry differs")
        work = Path(working)
        stage, final_database = work / "final", work / "final.db"
        rows = development.stage_images(images, stage, final)
        shared.extract_dev(stage, final_database, final, camera)
        with closing(shared.open_db(final_database)) as final_db:
            entries = shared.database_records(final_db)
            shared.require(set(entries) == set(final), "Final extraction cohort differs")
            for row in rows:
                name = row["name"]
                around = sorted(train, key=lambda member: (abs(positions[member] - positions[name]), member))
                passed, record = development.fit_view(final_db, train_db, camera, by_name, reconstruction.points3D,
                                                      name, entries[name], around[:shared.NEIGHBORS], row["sha256"])
                record["role"] = "final"
                (poses if passed else rejected)[name] = record
    development.verify_digests(root / "receipt.json", MAP_RECEIPT_SHA, model, db, receipt)
    verify_selection(selection, selection_sha)
    shared.require(shared.digest(manifest) == SPLIT_SHA, "Frozen Kitchen role manifest changed")
    return dict(phase=PHASE, status="PASS" if len(poses) == FINAL_COUNT and not rejected else "FAIL",
                phase328_manifest_sha256=SPLIT_SHA, map_phase=map_builder.PHASE,
                map_receipt_sha256=MAP_RECEIPT_SHA, map_files_sha256=receipt["model_files_sha256"],
                database_sha256=receipt["database_sha256"], scoring_selection_sha256=selection_sha,
                phase331_report_sha256=P331_REPORT_SHA, phase332_report_sha256=scoring["phase332_report_sha256"],
                replay_elapsed_limit=ELAPSED_LIMIT, replay_elapsed_gate_pass=scoring["replay_elapsed_gate_pass"],
                pycolmap=shared.pycolmap.__version__, numpy=shared.np.__version__,
                pycolmap_wheel_sha256=shared.WHEEL_SHA, map_audit=audit,
                phase330_reference_localizer_sha256=P330_SOURCE_SHA,
                phase326_reference_localizer_sha256=development.P326_LOCALIZER_SHA,
                camera_coordinate_convention="COLMAP pixel corners; W2C qvec wxyz",
                final_reads=len(final), dev_reads=0, legacy_pose_or_calibration_seed=False,
                calibration_refined=False, train_database_changed=False,
                thresholds=dict(temporal_neighbors=shared.NEIGHBORS, lowe_ratio_squared=shared.LOWE_RATIO_SQUARED,
                                max_error_px=shared.MAX_ERROR, min_inliers=shared.MIN_INLIERS,
                                min_inlier_ratio=shared.MIN_INLIER_RATIO, min_cells=shared.MIN_CELLS,
                                min_axis_span=shared.MIN_AXIS_SPAN, ransac_seed=shared.SEED),
                poses=poses, rejected=rejected)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("work", "images", "manifest", "wheel", "scoring-selection", "out"):
        parser.add_argument("--" + option, type=Path, required=True)
    parser.add_argument("--scoring-selection-sha256", required=True)
    args = parser.parse_args()
    args.out.mkdir()
    result = build(args.work, args.images, args.manifest, args.wheel, args.scoring_selection,
                   args.scoring_selection_sha256)
    with (args.out / "final_localization.json").open("x") as stream:
        json.dump(result, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
    return int(result["status"] != "PASS")


if __name__ == "__main__":
    raise SystemExit(main())
