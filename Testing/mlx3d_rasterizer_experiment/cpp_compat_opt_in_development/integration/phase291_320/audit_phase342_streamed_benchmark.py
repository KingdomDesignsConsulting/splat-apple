"""Read back the native streamed restart and its separate CPU preflight."""

import argparse
from datetime import datetime
from hashlib import sha256
import json
import math
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
sys.path.insert(0, str(ROOT))
from audit_phase323_independent_resume import check, digest, read
from audit_phase332_kitchen_archive_replay import gate
import audit_phase338_prepared_capacity as capacity

STAGE = "342"
SIZE = [640, 480]
FIXTURE_SHA = "a7c2514b2cedda32c40a0312749dfaee100caad03455fed6b9a0a06a3a458614"
MODULE = "mlx_gs.prepared_train_streamed"
MODES = ("reference", "before-edit", "resumed", "preview")
SEGMENTS = {"reference": (0, 121, [120]), "before-edit": (0, 119, []), "resumed": (119, 121, [120])}
CAMERA = "train-0090"


def verify_fixture(fixture):
    receipt_path = fixture / "receipt.json"
    descriptor_path = fixture / "descriptor.json"
    storage = fixture / "prepared"
    receipt, descriptor = read(receipt_path), read(descriptor_path)
    manifest = read(storage / "manifest.json")
    order = descriptor["sampler_order"]
    check(digest(receipt_path) == FIXTURE_SHA and receipt["phase"] == 341 and receipt["status"] == "PASS"
          and digest(descriptor_path) == receipt["descriptor_sha256"]
          and descriptor["version"] == 2 and descriptor["seed"] == 20402 and descriptor["size"] == SIZE
          and descriptor["views"] == [dict(id=f"train-{i:04d}", role="train") for i in range(255)]
          and sorted(order) == list(range(255)) and receipt["train_reads"] == receipt["verified_frames"] == 255
          and receipt["dev_reads"] == receipt["development_reads"] == receipt["final_reads"] == 0
          and digest(storage / "manifest.json") == receipt["prepared_sha256"] == descriptor["prepared_sha256"]
          and manifest == {key: receipt[key] for key in ("version", "format", "geometry_sha256", "target_index_sha256")}
          and manifest["format"] == "rgb8-packed16-v1" and receipt["shard_count"] == 16
          and receipt["frames_per_full_shard"] == 16 and receipt["total_target_bytes"] == 235_008_000,
          "Streamed fixture or train-only provenance differs")
    geometry, index_path = storage / "geometry.npz", storage / "target-index.bin"
    check(digest(geometry) == manifest["geometry_sha256"] and digest(index_path) == manifest["target_index_sha256"],
          "Streamed geometry or index identity differs")
    index = index_path.read_bytes()
    check(len(index) == 255 * 32 and receipt["bytes_per_target"] == 921_600, "Streamed target index differs")
    with np.load(geometry, allow_pickle=False) as arrays:
        camera = dict(id=CAMERA, role="train", size=SIZE,
                      w2c=arrays["W2C"][90].tolist(), intrinsics=arrays["intrinsics"][90].tolist())
    frame_bytes = receipt["bytes_per_target"]
    shard, slot = divmod(90, 16)
    with (storage / f"targets-{shard:03d}.rgb").open("rb") as stream:
        stream.seek(slot * frame_bytes)
        pixels = stream.read(frame_bytes)
    check(len(pixels) == frame_bytes and sha256(pixels).digest() == index[90 * 32:91 * 32],
          "Preview training target does not match its authenticated shard slot")
    return receipt, order, camera, np.frombuffer(pixels, dtype=np.uint8).reshape(480, 640, 3)


def verify_worker(entry, job, block, directory, manifest, dependency, previous):
    mode = MODES[block]
    name = f"real_streamed-640_4096x640x480_{block}_{mode}"
    path = directory / f"{name}.json"
    marker, worker = read(path.with_suffix(".checkpoint.json")), read(path)
    proof = worker["result"]
    output = path.with_suffix(".private")
    receipt = read(output / "receipt.json")
    check(entry == dict(name=name, result=worker, checkpoint=marker)
          and worker["job"] == marker["job"] == job and job["block"] == block and job["mode"] == mode
          and job["size"] == SIZE and job["gpu_ceiling"] == 15 and job["fixture_receipt_sha256"] == FIXTURE_SHA
          and worker["dependency_inventory_sha"] == dependency and marker["manifest"] == manifest
          and Path(marker["original"]).resolve() == directory and marker["report_sha"] == digest(path)
          and marker["log_sha"] == digest(path.with_suffix(".log")) and worker["status"] == "PASS"
          and marker["returncode"] == proof["returncode"] == 0 and proof["lease_inherited"] is True
          and proof["rss_bytes"] > 0 and math.isfinite(proof["wall_seconds"]) and proof["wall_seconds"] > 0
          and proof["module"] == ("mlx_gs.preview_checkpoint" if mode == "preview" else MODULE),
          "Streamed process or checkpoint marker differs")
    checksums = dict(receipt_sha256=digest(output / "receipt.json"),
                     stdout_sha256=digest(path.with_suffix(".stdout.json")),
                     stderr_sha256=digest(path.with_suffix(".stderr.log")))
    gpu = gate(marker)
    begin = datetime.fromisoformat(marker["gate"]["confirmations"][0]["utc"])
    end = datetime.fromisoformat(marker["completed_utc"])
    check(previous < begin < end and receipt == read(path.with_suffix(".stdout.json"))
          and worker["output_checksums"] == checksums and all(proof[key] == sha for key, sha in checksums.items()),
          "Streamed process timing, stdout, or receipt differs")
    return proof, output, receipt, gpu, end


def audit(report, fixture, preflight, source_checkout):
    raw = read(report)
    directory = report.with_name(report.stem + "_artifacts").resolve(strict=True)
    manifest, lease = raw["manifest"], raw["lock_events"]
    scripts = manifest["scripts"]
    baseline = source_checkout / HERE.parent.relative_to(ROOT)
    check(raw["status"] == "PASS" and raw["phase"] == manifest["phase"] == STAGE
          and raw["reused"] == 0 and raw["executed_verified"] == len(raw["workers"]) == 4
          and manifest == read(directory / "manifest.json")
          and all(digest(baseline / name) == expected for name, expected in scripts.items())
          and {"../../../../mlx_gs/prepared_train_streamed.py", "../../../../mlx_gs/preview_checkpoint.py",
               "prepare_phase341_kitchen_streamed.py"} <= set(scripts)
          and read(directory / "wheel_cache_manifest.json") == read(HERE / "wheels.json")
          and [entry["event"] for entry in lease] == ["acquired", "owner_closed"] and lease[0]["pid"] == lease[1]["pid"],
          "Streamed source, dependency or exclusivity evidence differs")
    fixture_receipt, order, camera, target = verify_fixture(fixture)
    cpu = read(preflight)
    validation = cpu["validation"]
    check(cpu["status"] == validation["status"] == "PASS" and cpu["jobs"] == manifest["jobs"]
          and validation["mode"] == "validation" and validation["version"] == 2 and validation["training_views"] == 255
          and validation["identity"] == fixture_receipt["descriptor_sha256"]
          and validation["prepared_sha256"] == fixture_receipt["prepared_sha256"]
          and validation["target_validation"] == "all_views", "CPU validation did not authenticate all 255 targets")
    outputs, measurements, train, admissions = {}, {}, {}, []
    previous = datetime.fromisoformat(lease[0]["utc"])
    for block, (mode, entry, job) in enumerate(zip(MODES, raw["workers"], manifest["jobs"], strict=True)):
        result, output, receipt, gpu, previous = verify_worker(
            entry, job, block, directory, manifest, raw["runtime_dependency_sha256"], previous)
        check(job["descriptor_sha256"] == fixture_receipt["descriptor_sha256"]
              and job["prepared_sha256"] == fixture_receipt["prepared_sha256"], "Streamed worker fixture changed")
        outputs[mode], measurements[mode] = output, result
        admissions.extend(gpu)
        if mode != "preview":
            check(receipt["version"] == 2 and receipt["target_validation"] == "consumed_views"
                  and receipt["prepared_sha256"] == job["prepared_sha256"]
                  and receipt["protocol_sha256"] == fixture_receipt["protocol_sha256"],
                  "Physical training did not authenticate consumed target bytes")
            with patch.multiple(capacity, SEGMENTS=SEGMENTS, SIZE=SIZE):
                train[mode] = capacity.training(output, result, job["descriptor_sha256"], order, camera, mode)
    check(previous < datetime.fromisoformat(lease[1]["utc"])
          and len({row[key] for row in measurements.values() for key in ("cli_pid", "worker_pid")}) == 8,
          "Streamed run did not execute four serialized fresh processes")
    reference, middle, resumed = (train[mode] for mode in MODES[:3])
    first, mid, last = (leg[0] for leg in (reference, middle, resumed))
    check(reference[1] == resumed[1] and all(np.array_equal(value, resumed[2][key])
                                            for key, value in reference[2].items())
          and first["checkpoint_sha256"] == last["checkpoint_sha256"]
          and first["last_loss"] == last["last_loss"] and last["resume_sha256"] == mid["checkpoint_sha256"]
          and first["preview_descriptor_sha256"] == last["preview_descriptor_sha256"],
          "Streamed resumed state differs from uninterrupted training")
    edit, = first["events"]
    cloned, split, pruned = (edit[key] for key in ("cloned", "split", "pruned"))
    check(last["events"] == [edit] and mid["events"] == [] and edit["step"] == 120
          and mid["population"] == edit["before"] == 4096
          and edit["after"] == edit["before"] + cloned + split - pruned == last["population"]
          and edit["next_id"] == middle[1]["runtime"]["next_id"] + cloned + 2 * split
          == reference[1]["runtime"]["next_id"] and min(cloned, split, pruned) >= 0 and cloned + split + pruned > 0,
          "Step-120 streamed lineage or population transaction differs")
    preview_path = outputs["preview"]
    preview, image_path = read(preview_path / "receipt.json"), preview_path / "preview.png"
    with Image.open(image_path) as image:
        check(image.mode == "RGB" and list(image.size) == SIZE, "Public streamed PNG raster differs")
        pixels = np.array(image)
    diagnostic = measurements["preview"]["diagnostics"]
    error = (pixels.astype(np.float64) - target) / 255
    check(preview["status"] == "PASS" and preview["version"] == 1 and preview["renderer"] == "bounded-sh0-v1"
          and preview["size"] == SIZE and preview["role"] == "train" and preview["camera_id"] == CAMERA
          and preview["frame_sha256"] == first["preview_frame_sha256"] == last["preview_frame_sha256"]
          and preview["checkpoint_sha256"] == first["checkpoint_sha256"]
          and preview["descriptor_sha256"] == first["preview_descriptor_sha256"]
          and preview["png_sha256"] == measurements["preview"]["png_sha256"] == digest(image_path)
          and sha256(pixels.tobytes()).hexdigest() == measurements["preview"]["decoded_rgb_sha256"]
          and diagnostic["role"] == "train" and diagnostic["camera"] == CAMERA
          and math.isclose(diagnostic["psnr_db"], -10 * math.log10(max(float(np.mean(error ** 2)), 1e-10)))
          and math.isclose(diagnostic["mean_abs_error"], float(np.mean(np.abs(error)))),
          "Streamed public preview or independently recomputed diagnostics differ")
    matrix = raw["matrix"]
    check(matrix["rows"] == measurements and matrix["events"] == [edit] and matrix["dimensions"] == SIZE
          and all(matrix[key] is True for key in ("exact_checkpoint", "exact_population_edit",
                                                 "exact_float32_rgb", "public_png_verified"))
          and matrix["cli_processes"] == 4 and matrix["compared_tensors"] == 19
          and matrix["executed_updates"] == [121, 119, 2] and matrix["unique_train_views"] == 121
          and matrix["raw_image_reads"] == matrix["dev_reads"] == matrix["final_reads"] == 0
          and matrix["public_preview_diagnostics"] == diagnostic
          and matrix["last_training_loss"] == first["last_loss"]
          and matrix["benchmark"]["reference_update_seconds"] == first["training_seconds"]
          and math.isclose(matrix["benchmark"]["reference_updates_per_second"], 121/first["training_seconds"])
          and matrix["max_process_rss_bytes"] == max(row["rss_bytes"] for row in measurements.values()),
          "Streamed aggregate differs from actual publications")
    return dict(status="VERIFIED", phase=342, report_sha256=digest(report), cpu_preflight_sha256=digest(preflight),
                fixture_receipt_sha256=FIXTURE_SHA, verified_cpu_targets=255, native_training_view_authentication=True,
                output_resolution=SIZE, target_storage_bytes=235_008_000, shards=16, admitted_gpu_pct=admissions,
                fresh_cli_processes=4, exact_checkpoint=True, endpoint_sha256=first["checkpoint_sha256"],
                compared_tensors=19, population_edit=edit, exact_float32_preview=True,
                public_png_sha256=preview["png_sha256"], train_preview_only=diagnostic,
                preview_interactions=preview["render"]["interactions"], checkpoint_last_training_loss=first["last_loss"],
                benchmark=matrix["benchmark"], max_process_rss_bytes=matrix["max_process_rss_bytes"],
                wall_seconds={mode: value["wall_seconds"] for mode, value in measurements.items()},
                raw_image_reads=0, dev_reads=0, final_reads=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("report", "fixture", "preflight", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--source-checkout", type=Path, default=ROOT)
    args = parser.parse_args()
    result = audit(args.report, args.fixture, args.preflight, args.source_checkout)
    with args.out.open("x") as stream:
        json.dump(result, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
