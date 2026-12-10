"""Verify the four fresh-process capacity receipts and public PNG on CPU."""

import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import sys

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
sys.path.insert(0, str(ROOT))
from audit_phase323_independent_resume import check, digest, read
from audit_phase332_kitchen_archive_replay import gate
from mlx_gs.training import practical_checkpoint as codec

FIXTURE_SHA = "79be010fd1574a2dc520e8d65b71170ce0a94c458681b166870002c3e5570cb6"
P336_TRAIN_SHA = "171756f5204ef5052d0bafb41871466cec0da6398934d33ea9bd369d05dda4f0"
P335_PREVIEW_SHA = "8dc2f929bcf41b11afe3d738d1e5d535eebfb9f2e149be3cad36b1dc331ceaf2"
SIZE = [336, 252]
MODES = ("reference", "before-edit", "resumed", "preview")
SEGMENTS = {"reference": (0, 241, [120, 240]), "before-edit": (0, 239, [120]),
            "resumed": (239, 241, [240])}
CAMERA = "train-0090"


def training(directory, observed, descriptor_sha, order, camera, mode):
    receipt = read(directory / "receipt.json")
    spec_path, model = directory / "preview.json", directory / "model.splat"
    spec = read(spec_path)
    header, arrays = codec.load(model, descriptor_sha)
    start, end, event_steps = SEGMENTS[mode]
    raw_edits = receipt["events"]
    check(receipt["status"] == "PASS" and receipt["mode"] == "training"
          and receipt["backend"] == "deterministic-sh0-v1" and receipt["identity"] == descriptor_sha
          and receipt["seed"] == header["runtime"]["seed"] == 20402
          and receipt["training_views"] == 255 and receipt["view_indices"] == order[start:end]
          and header["runtime"]["sampler_order"] == order
          and receipt["start_step"] == observed["start_step"] == start
          and receipt["step"] == observed["end_step"] == header["steps"] == end
          and receipt["edits"] == header["runtime"]["edits"] == end // 120
          and [row["step"] for row in raw_edits] == event_steps and raw_edits == observed["events"]
          and receipt["population"] == header["population"] == observed["population"]
          and receipt["preview_camera_id"] == CAMERA
          and spec["identity"] == descriptor_sha and spec["camera"] == camera
          and observed["checkpoint_sha256"] == receipt["checkpoint_sha256"] == spec["checkpoint_sha256"] == digest(model)
          and observed["preview_descriptor_sha256"] == receipt["preview_descriptor_sha256"] == digest(spec_path)
          and observed["preview_frame_sha256"] == receipt["preview_frame_sha256"]
          and observed["preview_interactions"] == receipt["preview_interactions"]
          and 0 <= receipt["preview_interactions"] <= 2_000_000 and observed["tensor_count"] == len(arrays) == 19
          and math.isfinite(receipt["last_loss"]) and receipt["last_loss"] == observed["last_loss"]
          and receipt["training_seconds"] == observed["training_seconds"] > 0
          and observed["wall_seconds"] >= receipt["training_seconds"], f"Training segment differs: {mode}")
    return receipt, header, arrays


def check_edits(ref, mid, resumed):
    first, second = ref[0]["events"]
    check(mid[0]["events"] == [first] and resumed[0]["events"] == [second]
          and first["before"] == 4096 and first["after"] == second["before"] == mid[1]["population"]
          and second["after"] == ref[1]["population"] == resumed[1]["population"]
          and first["next_id"] == mid[1]["runtime"]["next_id"]
          and second["next_id"] == ref[1]["runtime"]["next_id"], "Checkpoint populations do not join across edits")
    for event in (first, second):
        clone, split, prune = (event[key] for key in ("cloned", "split", "pruned"))
        check(min(clone, split, prune) >= 0 and max(clone, split, prune) > 0
              and event["after"] == event["before"] + clone + split - prune,
              "Population edit is empty or violates its accounting")
    check(second["next_id"] == first["next_id"] + second["cloned"] + 2 * second["split"],
          "Population lineage allocation differs at the second edit")
    return [first, second]


def audit(report, fixture, source_checkout):
    raw = read(report)
    directory = report.with_name(report.stem + "_artifacts")
    manifest = raw["manifest"]
    baseline = source_checkout / HERE.parent.relative_to(ROOT)
    hashes = manifest["scripts"]
    lease = raw["lock_events"]
    check(raw["status"] == "PASS" and raw["phase"] == manifest["phase"] == "338"
          and raw["reused"] == 0 and raw["executed_verified"] == len(raw["workers"]) == 4
          and manifest == read(directory / "manifest.json")
          and all(digest(baseline / name) == value for name, value in hashes.items())
          and hashes["../../../../mlx_gs/prepared_train.py"] == P336_TRAIN_SHA
          and hashes["../../../../mlx_gs/preview_checkpoint.py"] == P335_PREVIEW_SHA
          and read(directory / "wheel_cache_manifest.json") == read(HERE / "wheels.json")
          and [row["event"] for row in lease] == ["acquired", "owner_closed"] and lease[0]["pid"] == lease[1]["pid"],
          "Capacity source, dependencies or exclusive lease receipt differs")
    descriptor, receipt = read(fixture / "descriptor.json"), read(fixture / "receipt.json")
    descriptor_sha = digest(fixture / "descriptor.json")
    bundle = fixture / "prepared.npz"
    check(digest(fixture / "receipt.json") == FIXTURE_SHA and receipt["initial_population"] == 4096
          and descriptor_sha == receipt["descriptor_sha256"] and digest(bundle) == receipt["prepared_sha256"]
          == descriptor["prepared_sha256"] and receipt["size"] == descriptor["size"] == SIZE
          and bundle.stat().st_size == receipt["prepared_bytes"] == 65_029_934
          and receipt["dev_reads"] == receipt["final_reads"] == 0 and receipt["train_reads"] == 255,
          "Capacity fixture differs")
    with np.load(bundle, allow_pickle=False) as values:
        camera = dict(id=CAMERA, role="train", size=SIZE,
                      w2c=values["W2C"][90].tolist(), intrinsics=values["intrinsics"][90].tolist())
        target = values["targets"][90]
    order = descriptor["sampler_order"]
    tiers, outputs, results, admissions = {}, {}, {}, []
    for block, (mode, entry, job) in enumerate(zip(MODES, raw["workers"], manifest["jobs"], strict=True)):
        name = f"real_prepared-capacity_4096x336x252_{block}_{mode}"
        path = directory / f"{name}.json"
        wrapper, marker = read(path), read(path.with_suffix(".checkpoint.json"))
        observed = wrapper["result"]
        output = path.with_suffix(".private")
        check(entry["name"] == name and entry["result"] == wrapper and entry["checkpoint"] == marker
              and wrapper["job"] == marker["job"] == job
              and job["mode"] == mode and job["block"] == block and job["gpu_ceiling"] == 15
              and job["descriptor_sha256"] == descriptor_sha and job["prepared_sha256"] == receipt["prepared_sha256"]
              and job["fixture_receipt_sha256"] == FIXTURE_SHA and job["size"] == SIZE
              and marker["manifest"] == manifest and marker["returncode"] == observed["returncode"] == 0
              and Path(marker["original"]).resolve() == directory.resolve()
              and digest(path) == marker["report_sha"] and digest(path.with_suffix(".log")) == marker["log_sha"]
              and wrapper["status"] == "PASS" and wrapper["dependency_inventory_sha"] == raw["runtime_dependency_sha256"]
              and observed["lease_inherited"] and observed["rss_bytes"] > 0 and math.isfinite(observed["wall_seconds"])
              and observed["wall_seconds"] > 0 and observed["worker_pid"] != observed["cli_pid"]
              and digest(output / "receipt.json") == observed["receipt_sha256"]
              and observed["module"] == ("mlx_gs.preview_checkpoint" if mode == "preview" else "mlx_gs.prepared_train"),
              "Capacity wrapper or child provenance differs")
        for suffix, key in (("stdout.json", "stdout_sha256"), ("stderr.log", "stderr_sha256")):
            check(digest(directory / f"{name}.{suffix}") == observed[key], "Child process log differs")
        check(read(output / "receipt.json") == read(directory / f"{name}.stdout.json")
              and wrapper["output_checksums"] == {k: observed[k] for k in
                                                  ("receipt_sha256", "stdout_sha256", "stderr_sha256")},
              "Child stdout or output receipt differs")
        admissions.extend(gate(marker))
        outputs[mode], results[mode] = output, observed
        if mode in SEGMENTS:
            tiers[mode] = training(output, observed, descriptor_sha, order, camera, mode)
    check(len({row[k] for row in results.values() for k in ("cli_pid", "worker_pid")}) == 8,
          "Fresh CLI process identities overlap")
    reference, before, resumed = (tiers[mode] for mode in MODES[:3])
    check(reference[1] == resumed[1] and all(np.array_equal(value, resumed[2][key])
                                            for key, value in reference[2].items())
          and reference[0]["checkpoint_sha256"] == resumed[0]["checkpoint_sha256"]
          and resumed[0]["resume_sha256"] == before[0]["checkpoint_sha256"]
          and reference[0]["last_loss"] == resumed[0]["last_loss"]
          and reference[0]["preview_descriptor_sha256"] == resumed[0]["preview_descriptor_sha256"],
          "Resumed checkpoint or source does not match the uninterrupted prologue")
    edits = check_edits(reference, before, resumed)
    rendered = read(outputs["preview"] / "receipt.json")
    png = outputs["preview"] / "preview.png"
    observed = results["preview"]
    with Image.open(png) as image:
        check(image.mode == "RGB" and list(image.size) == SIZE, "Installed preview has a different raster")
        rgb = np.array(image)
    difference = (rgb.astype(np.float64) - target) / 255
    diagnostic = observed["diagnostics"]
    check(rendered["status"] == "PASS" and rendered["mode"] == "preview" and rendered["role"] == "train"
          and rendered["size"] == SIZE and rendered["camera_id"] == CAMERA and rendered["step"] == 241
          and rendered["frame_sha256"] == observed["preview_frame_sha256"] == reference[0]["preview_frame_sha256"]
          == resumed[0]["preview_frame_sha256"]
          and rendered["png_sha256"] == observed["png_sha256"] == digest(png)
          and sha256(rgb.tobytes()).hexdigest() == observed["decoded_rgb_sha256"]
          and rendered["checkpoint_sha256"] == reference[0]["checkpoint_sha256"]
          and rendered["descriptor_sha256"] == reference[0]["preview_descriptor_sha256"]
          and diagnostic["role"] == "train" and diagnostic["camera"] == CAMERA
          and math.isclose(diagnostic["psnr_db"], -10 * math.log10(max(float(np.mean(difference ** 2)), 1e-10)))
          and math.isclose(diagnostic["mean_abs_error"], float(np.mean(np.abs(difference)))),
          "Public preview or independently calculated train diagnostic differs")
    matrix = raw["matrix"]
    check(matrix["rows"] == results and matrix["events"] == edits
          and all(matrix[key] is True for key in
                  ("exact_checkpoint", "exact_population_edits", "exact_float32_rgb", "public_png_verified"))
          and matrix["dimensions"] == SIZE and matrix["compared_tensors"] == 19 and matrix["cli_processes"] == 4
          and matrix["executed_updates"] == [241, 239, 2] and matrix["unique_train_views"] == 241
          and matrix["dev_reads"] == matrix["final_reads"] == 0
          and matrix["public_preview_diagnostics"] == diagnostic
          and matrix["max_process_rss_bytes"] == max(row["rss_bytes"] for row in results.values()),
          "Capacity summary differs from preserved worker artifacts")
    return dict(status="VERIFIED", phase=338, report_sha256=digest(report), fixture_receipt_sha256=FIXTURE_SHA,
                submitted_dimensions=SIZE, admissions_pct=admissions, fresh_cli_processes=4,
                verified_tensors=19, exact_checkpoint=True, endpoint_sha256=reference[0]["checkpoint_sha256"],
                identical_preview_float32_rgb=True, public_png_sha256=observed["png_sha256"],
                decoded_rgb_sha256=observed["decoded_rgb_sha256"], completed_training_updates=[241, 239, 2],
                edit_counts=edits, dev_image_reads=0, final_image_reads=0, train_preview_only=diagnostic,
                preview_interactions=rendered["render"]["interactions"],
                peak_process_rss_bytes=matrix["max_process_rss_bytes"],
                wall_seconds={mode: row["wall_seconds"] for mode, row in results.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("report", "fixture", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--source-checkout", type=Path, default=ROOT)
    args = parser.parse_args()
    result = audit(args.report, args.fixture, args.source_checkout)
    with args.out.open("x") as stream:
        json.dump(result, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
