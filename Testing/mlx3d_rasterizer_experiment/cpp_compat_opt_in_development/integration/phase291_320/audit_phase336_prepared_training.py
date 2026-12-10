"""Read back the protected prepared-training result without importing MLX."""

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

LEGS = {"reference": ("reference", 0, 121), "before_edit": ("before-edit", 0, 119),
        "resumed": ("resumed", 119, 121)}
PREVIEWS = {"reference_preview": ("reference-preview", "reference"),
            "resumed_preview": ("resumed-preview", "resumed")}
CAMERA = "train-0090"


def json_sha(value):
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return sha256(encoded + b"\n").hexdigest()


def verify_training(directory, leg, stage, raw, job, fixture, order):
    alias, start, finish = stage
    output = directory / alias
    receipt_path, model, spec_path = (output / name for name in ("receipt.json", "model.splat", "preview.json"))
    receipt, spec = read(receipt_path), read(spec_path)
    identity = job["descriptor_sha256"]
    header, params = codec.load(model, identity)
    check(receipt == raw["receipt"] and raw["receipt_sha256"] == digest(receipt_path)
          and receipt["status"] == "PASS" and receipt["mode"] == "training"
          and receipt["backend"] == "deterministic-sh0-v1"
          and receipt["identity"] == header["identity"] == identity
          and receipt["prepared_sha256"] == job["prepared_sha256"]
          and receipt["protocol_sha256"] == fixture["protocol_sha256"]
          and receipt["seed"] == header["runtime"]["seed"] == job["seed"]
          and receipt["training_views"] == job["train_views"] == 255
          and receipt["start_step"] == start and receipt["step"] == header["steps"] == finish
          and receipt["population"] == header["population"]
          and receipt["view_indices"] == order[start:finish] and header["runtime"]["sampler_order"] == order
          and receipt["edits"] == header["runtime"]["edits"]
          and receipt["checkpoint_sha256"] == digest(model) == spec["checkpoint_sha256"]
          and receipt["preview_descriptor_sha256"] == digest(spec_path)
          and receipt["preview_camera_id"] == spec["camera"]["id"] == CAMERA
          and raw["state_sha256"] == json_sha(header) and raw["tensor_count"] == len(params) == 19,
          f"Training artifacts differ in {leg}")
    check(math.isfinite(receipt["last_loss"]) and receipt["training_seconds"] > 0
          and math.isfinite(raw["wall_seconds"]) and raw["wall_seconds"] >= receipt["training_seconds"]
          and spec["identity"] == identity and spec["renderer"] == "bounded-sh0-v1"
          and spec["camera"]["role"] == "train" and spec["camera"]["size"] == [256, 192]
          and spec["provenance"] == {
              "prepared_sha256": job["prepared_sha256"], "protocol_sha256": fixture["protocol_sha256"]
          }, f"Training provenance differs in {leg}")
    return receipt, header, params, spec


def verify_preview(directory, alias, raw, trained):
    output = directory / alias
    metadata, png = output / "receipt.json", output / "preview.png"
    receipt = read(metadata)
    check(receipt == raw["receipt"] and raw["receipt_sha256"] == digest(metadata)
          and receipt["status"] == "PASS" and receipt["mode"] == "preview"
          and receipt["renderer"] == "bounded-sh0-v1" and receipt["role"] == "train"
          and receipt["camera_id"] == CAMERA and receipt["step"] == 121 and receipt["size"] == [256, 192]
          and receipt["frame_sha256"] == trained["preview_frame_sha256"]
          and receipt["render"]["interactions"] == trained["preview_interactions"]
          and receipt["descriptor_sha256"] == trained["preview_descriptor_sha256"]
          and receipt["checkpoint_sha256"] == trained["checkpoint_sha256"]
          and receipt["identity"] == trained["identity"] and receipt["png_sha256"] == digest(png)
          and math.isfinite(raw["wall_seconds"]) and raw["wall_seconds"] > 0, "Preview receipt differs")
    with Image.open(png) as image:
        check(image.mode == "RGB" and image.size == (256, 192), "PNG is not the requested RGB frame")
        decoded = sha256(np.asarray(image).tobytes()).hexdigest()
    check(decoded == raw["decoded_rgb_sha256"], "Decoded RGB differs from the worker")
    return receipt["frame_sha256"], receipt["png_sha256"], decoded


def audit(report, fixture_directory):
    raw = read(report)
    manifest = raw["manifest"]
    artifacts = report.with_name(report.stem + "_artifacts")
    events = raw["lock_events"]
    check(raw["status"] == "PASS" and raw["phase"] == manifest["phase"] == "336"
          and raw["reused"] == 0 and raw["executed_verified"] == len(raw["workers"]) == 1
          and manifest == read(artifacts / "manifest.json")
          and all(digest(HERE.parent / name) == expected for name, expected in manifest["scripts"].items())
          and "../../../../mlx_gs/prepared_train.py" in manifest["scripts"]
          and "../../../../mlx_gs/preview_checkpoint.py" in manifest["scripts"]
          and read(artifacts / "wheel_cache_manifest.json") == read(HERE / "wheels.json")
          and [row["event"] for row in events] == ["acquired", "owner_closed"]
          and events[0]["pid"] == events[1]["pid"], "Physical source, exclusivity or dependency manifest differs")
    entry, = raw["workers"]
    job, = manifest["jobs"]
    name = "real_kitchen-prepared_4096x256x192_0_public-resume"
    worker_path = artifacts / (name + ".json")
    worker, marker = read(worker_path), read(worker_path.with_suffix(".checkpoint.json"))
    check(entry["name"] == name and worker == entry["result"] and marker == entry["checkpoint"]
          and worker["job"] == marker["job"] == job and marker["manifest"] == manifest and marker["returncode"] == 0
          and worker["status"] == "PASS" and digest(worker_path) == marker["report_sha"]
          and digest(worker_path.with_suffix(".log")) == marker["log_sha"]
          and worker["dependency_inventory_sha"] == raw["runtime_dependency_sha256"], "Worker receipt differs")
    admissions = gate(marker)
    fixture_path = fixture_directory / "receipt.json"
    descriptor_path = fixture_directory / "descriptor.json"
    fixture, descriptor = read(fixture_path), read(descriptor_path)
    order = descriptor["sampler_order"]
    prior = read(HERE / "phase331_kitchen_three_arm_readback.json")
    original, = [row for row in prior["workers"] if row["seed"] == 20402 and row["mode"] == "derivative-shuffle"]
    check(prior["screen"]["nomination_pass"] and fixture["phase331_report_sha256"] == prior["report_sha256"]
          and fixture["phase331_inputset_sha256"] == prior["inputset_sha256"]
          and fixture["map_receipt_sha256"] == prior["map_receipt_sha256"]
          and fixture["protocol_sha256"] == descriptor["protocol_sha256"] == prior["protocol_sha256"]
          and fixture["original_worker_sha256"] == original["worker_sha256"], "Prepared parent differs")
    check(job["seed"] == fixture["seed"] == descriptor["seed"] == 20402
          and job["gpu_ceiling"] == 15 and job["preview_camera"] == CAMERA
          and [job["before_edit"], job["edit"], job["endpoint"]] == [119, 120, 121]
          and fixture["status"] == "PASS" and fixture["phase"] == 336
          and fixture["train_reads"] == 255 and fixture["dev_reads"] == fixture["final_reads"] == 0
          and descriptor["views"] == [dict(id=f"train-{i:04d}", role="train") for i in range(255)]
          and descriptor["size"] == [256, 192] and sorted(order) == list(range(255))
          and digest(fixture_path) == job["fixture_receipt_sha256"]
          and digest(descriptor_path) == job["descriptor_sha256"] == fixture["descriptor_sha256"]
          and digest(fixture_directory / "prepared.npz") == descriptor["prepared_sha256"] == job["prepared_sha256"]
          == fixture["prepared_sha256"], "Train-only prepared fixture differs")
    with np.load(fixture_directory / "prepared.npz", allow_pickle=False) as prepared:
        camera = dict(id=CAMERA, role="train", size=[256, 192],
                      intrinsics=prepared["intrinsics"][90].tolist(), w2c=prepared["W2C"][90].tolist())
    private = worker_path.with_suffix(".private")
    physical = worker["result"]
    expected_names = LEGS.keys() | PREVIEWS.keys()
    check(worker["output_checksums"] == {key: physical[key]["receipt_sha256"] for key in expected_names},
          "Worker output bindings differ")
    legs = {leg: verify_training(private, leg, stage, physical[leg], job, fixture, order)
            for leg, stage in LEGS.items()}
    check(all(value[3]["camera"] == camera for value in legs.values()),
          "Preview geometry differs from the prepared training camera")
    reference, initial, resumed = (legs[leg] for leg in LEGS)
    initial_receipt, initial_header, _, _ = initial
    left, left_header, left_arrays, left_view = reference
    right, right_header, right_arrays, right_view = resumed
    check(left_header == right_header and left_view == right_view and left_arrays.keys() == right_arrays.keys()
          and all(np.array_equal(left_arrays[key], right_arrays[key]) for key in left_arrays)
          and left["checkpoint_sha256"] == right["checkpoint_sha256"]
          and left["preview_descriptor_sha256"] == right["preview_descriptor_sha256"]
          and right["resume_sha256"] == initial_receipt["checkpoint_sha256"], "Resume endpoint differs")
    edit, = left["events"]
    check(right["events"] == [edit] and initial_receipt["events"] == []
          and initial_header["runtime"]["edits"] == 0 and left_header["runtime"]["edits"] == 1
          and edit["step"] == 120 and edit["before"] == initial_header["population"]
          and edit["after"] == left_header["population"] == edit["before"] + edit["cloned"] + edit["split"] - edit["pruned"]
          and edit["next_id"] == left_header["runtime"]["next_id"]
          and edit["cloned"] + edit["split"] + edit["pruned"] > 0, "Population transition differs")
    images = [verify_preview(private, alias, physical[key], legs[leg][0])
              for key, (alias, leg) in PREVIEWS.items()]
    check(images[0] == images[1], "Reference and resumed images differ")
    matrix = raw["matrix"]
    samples = [sample for key in expected_names for sample in physical[key]["resources"]]
    check(matrix["wall_seconds"] == {key: physical[key]["wall_seconds"] for key in expected_names}
          and matrix["peak_allocator_bytes"] == max(s["allocator"]["peak"] for s in samples)
          and matrix["max_sampled_live_cache_bytes"] == max(
              s["allocator"]["active"] + s["allocator"]["cache"] for s in samples)
          and matrix["min_sampled_free_pct"] == min(s["free_pct"] for s in samples),
          "Reported resource observations differ")
    check(all(matrix[key] is True and physical[key] is True for key in
              ("exact_checkpoint", "exact_population_edit", "exact_float32_rgb", "exact_png"))
          and physical["compared_tensors"] == matrix["compared_tensors"] == len(left_arrays)
          and matrix["executed_updates"] == physical["executed_updates"] == [121, 119, 2]
          and matrix["unique_train_views"] == physical["unique_train_views"] == 121
          and matrix["edit"] == physical["edit"] == edit
          and matrix["dev_reads"] == matrix["final_reads"] == physical["dev_reads"] == physical["final_reads"] == 0
          and matrix["checkpoints"] == {key: legs[key][0]["checkpoint_sha256"] for key in LEGS}
          and matrix["preview_frame_sha256"] == images[0][0] and matrix["preview_png_sha256"] == images[0][1],
          "Reported compatibility evidence differs")
    return dict(status="VERIFIED", phase=336, report_sha256=digest(report), worker_sha256=digest(worker_path),
                fixture_receipt_sha256=digest(fixture_path), descriptor_sha256=digest(descriptor_path),
                admitted_gpu_pct=admissions, checkpoint_tensors_per_endpoint=len(left_arrays),
                decoded_rgb_sha256=images[0][2], audit_result=matrix)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("report", "fixture", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.report, args.fixture)
    with args.out.open("x") as file:
        json.dump(result, file, indent=2, sort_keys=True, allow_nan=False)
        file.write("\n")


if __name__ == "__main__":
    main()
