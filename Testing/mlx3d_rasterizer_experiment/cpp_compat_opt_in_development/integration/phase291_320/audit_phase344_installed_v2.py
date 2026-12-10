"""Verify installed streamed continuation, spill preview, and the earlier safe refusal."""

import argparse
from datetime import datetime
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

CPU = "fb0956e47bd137f50a94231ca3acf2cac8c612483d5ec84fd795de2ca56f70c9"
PROFILE = "e46b992c871f619ed0da33b40479008727ba40e2f58df3a37aa6f4ef9e712835"
WHEEL = "ca25d175dea82271dc15463ed3a71bcba5a4b6c9072bd9f41fd950c08161b18c"
CASES = ("real_installed-v2_4096x640x480_0_resumed", "real_installed-v2_2x32x16_1_spill-preview")


def verify_attempt(refused, manifest):
    attempt = read(refused)
    artifact = refused.with_name(refused.stem + "_artifacts")
    lock = attempt["lock_events"]
    check(attempt["phase"] == "344" and attempt["status"] == "INCOMPLETE"
          and attempt["error"].startswith("GPU_LOCK_BUSY: legacy experiment PID(s)")
          and attempt["workers"] == [] and attempt["executed_verified"] == attempt["reused"] == 0
          and attempt["manifest"] == manifest == read(artifact / "manifest.json")
          and [row["event"] for row in lock] == ["acquired", "owner_closed"]
          and lock[0]["pid"] == lock[1]["pid"] and not list(artifact.glob("*.checkpoint.json")),
          "Original refusal no longer matches admission-only evidence")
    return dict(report_sha256=digest(refused), condition="competing legacy experiment detected",
                native_workers_started=0, native_workers_verified=0,
                gpu_probe_percentages=[row["utilization_pct"] for batch in attempt["gpu_gate_attempts"] for row in batch],
                lease_closed=True)


def verify_origin(record, source, module, required):
    check(record["isolated"] is True and record["venv"] is True
          and record["main"] == module and record["path_excludes_checkout"] is True
          and record["checkout_imports"] == record["errors"] == []
          and set(record["search_path_classes"]) == {"venv-site", "base-stdlib", "stdlib-extension", "stdlib-zip"}
          and set(required) <= set(record["project_files"])
          and all(source.get(name) == checksum for name, checksum in record["project_files"].items()),
          "Installed child imported a different package source")


def training(output, data, source):
    archived_directory = ROOT / source["previous_dir"]
    baseline = archived_directory / source["reference_path"] / "model.splat"
    previous = archived_directory / source["before_path"] / "model.splat"
    expected = archived_directory / source["resume_receipt_path"] / "receipt.json"
    reference_receipt = archived_directory / source["reference_path"] / "receipt.json"
    candidate = output / "model.splat"
    first, second = (codec.load(path, data["identity"]) for path in (baseline, candidate))
    prior = read(expected)
    check(digest(HERE / "phase342_streamed_benchmark_readback.json") == source["phase342_readback_sha256"]
          and digest(expected) == source["expected_receipt_sha256"]
          and digest(reference_receipt) == source["reference_receipt_sha256"]
          and digest(previous) == data["resume_sha256"] == source["resume_sha256"]
          and digest(candidate) == digest(baseline) == data["checkpoint_sha256"] == source["endpoint_sha256"]
          and candidate.read_bytes() == baseline.read_bytes() and first[0] == second[0]
          and len(first[1]) == len(second[1]) == 19
          and all(np.array_equal(first[1][key], second[1][key]) for key in first[1])
          and set(data) == set(prior) and all(data[key] == value for key, value in prior.items()
                                             if key != "training_seconds")
          and digest(output / "preview.json") == data["preview_descriptor_sha256"]
          and data["version"] == 2 and data["start_step"] == 119 and data["step"] == 121
          and data["target_validation"] == "consumed_views", "Installed resume differs from frozen native artifacts")
    return dict(exact_checkpoint=True, checkpoint_sha256=digest(candidate), compared_tensors=19,
                start_step=119, final_step=121, preview_frame_sha256=data["preview_frame_sha256"])


def render(output, data, source):
    prior_path = HERE / "phase340_corrected_preview_readback.json"
    prior = read(prior_path)
    image_file = output / "preview.png"
    with Image.open(image_file) as picture:
        check(picture.mode == "RGB" and picture.size == (32, 16)
              and picture.getpixel((24, 8)) == (100, 0, 0)
              and picture.getpixel((8, 8)) == (0, 100, 0), "Installed overflow render layout differs")
        decoded = sha256(picture.tobytes()).hexdigest()
    check(digest(prior_path) == source["phase340_readback_sha256"]
          and data["descriptor_sha256"] == source["descriptor_sha256"]
          and data["checkpoint_sha256"] == source["checkpoint_sha256"]
          and data["renderer"] == "bounded-sh0-keyfix-v2" and data["version"] == 2
          and data["frame_sha256"] == prior["corrected_frame_sha256"]
          and data["png_sha256"] == prior["corrected_png_sha256"] == digest(image_file)
          and data["render"]["interactions"] == prior["corrected_interactions"] == 2,
          "Installed corrected preview hashes differ")
    return dict(exact_rgb=True, exact_png=True, frame_sha256=data["frame_sha256"],
                png_sha256=digest(image_file), decoded_sha256=decoded, interactions=2)


def audit(report, refused, wheel):
    raw = read(report)
    manifest, locks = raw["manifest"], raw["lock_events"]
    directory = report.with_name(report.stem + "_artifacts").resolve(strict=True)
    profile_path, cpu_path = HERE / "phase344_source_profile.json", HERE / "phase344_installed_cpu_receipt.json"
    profile, cpu = read(profile_path), read(cpu_path)
    check(digest(profile_path) == PROFILE and digest(cpu_path) == CPU
          and digest(wheel) == WHEEL == cpu["wheel_sha256"] and cpu["status"] == "PASS"
          and source_inventory_acceptable(profile, cpu),
          "Installed wheel or CPU source profile identity differs")
    check(raw["status"] == "PASS" and raw["phase"] == manifest["phase"] == "344"
          and raw["reused"] == 0 and raw["executed_verified"] == len(raw["workers"]) == 2
          and manifest == read(directory / "manifest.json")
          and all(digest(HERE.parent / key) == value for key, value in manifest["scripts"].items())
          and read(directory / "wheel_cache_manifest.json") == read(HERE / "wheels.json")
          and [row["event"] for row in locks] == ["acquired", "owner_closed"] and locks[0]["pid"] == locks[1]["pid"],
          "Installed physical source or lease evidence differs")
    first_attempt = verify_attempt(refused, manifest)
    rows = []
    pids = set()
    previous = datetime.fromisoformat(locks[0]["utc"])
    for name, entry, job in zip(CASES, raw["workers"], manifest["jobs"], strict=True):
        path = directory / f"{name}.json"
        marker, worker = read(path.with_suffix(".checkpoint.json")), read(path)
        evidence = worker["result"]
        outcome = evidence["result"]
        origin_path = path.with_suffix(".origin.json")
        origin = read(origin_path)
        out = path.with_suffix(".private")
        check(entry == dict(name=name, result=worker, checkpoint=marker)
              and worker["job"] == marker["job"] == job and job["wheel_sha256"] == WHEEL
              and job["source_profile_sha256"] == PROFILE and job["gpu_ceiling"] == 15
              and worker["dependency_inventory_sha"] == raw["runtime_dependency_sha256"]
              and marker["manifest"] == manifest and worker["status"] == "PASS"
              and marker["returncode"] == evidence["returncode"] == 0 and evidence["lease_inherited"] is True
              and marker["report_sha"] == digest(path) and marker["log_sha"] == digest(path.with_suffix(".log"))
              and Path(marker["original"]).resolve() == directory
              and raw["matrix"]["rows"][job["mode"]] == evidence
              and evidence["rss_bytes"] > 0 and math.isfinite(evidence["wall_seconds"]) and evidence["wall_seconds"] > 0,
              "Installed worker receipt differs")
        checksums = dict(receipt_sha256=digest(out / "receipt.json"), origin_sha256=digest(origin_path),
                         stdout_sha256=digest(path.with_suffix(".stdout.json")),
                         stderr_sha256=digest(path.with_suffix(".stderr.log")))
        check(worker["output_checksums"] == checksums and origin == evidence["origin"]
              and all(evidence[key] == value for key, value in checksums.items())
              and read(out/"receipt.json") == read(path.with_suffix(".stdout.json")) == outcome,
              "Installed child origin or output bytes differ")
        sampled = gate(marker)
        begin = datetime.fromisoformat(marker["gate"]["confirmations"][0]["utc"])
        end = datetime.fromisoformat(marker["completed_utc"])
        check(previous < begin < end, "Installed child admissions overlap")
        previous = end
        pids.update((evidence["cli_pid"], evidence["worker_pid"]))
        if job["mode"] == "resumed":
            verify_origin(origin, profile["source_inventory"], "mlx_gs.prepared_train_streamed",
                          ("prepared_train_streamed.py", "prepared_train.py", "training/deterministic_shape.py"))
            check(0 < outcome["training_seconds"] <= evidence["wall_seconds"], "Resume timing differs")
            proof = training(out, outcome, profile["streamed"])
        else:
            verify_origin(origin, profile["source_inventory"], "mlx_gs.preview_checkpoint",
                          ("preview_checkpoint.py", "training/bounded_tiles_keyfix.py"))
            proof = render(out, outcome, profile["corrected_preview"])
            check(proof["decoded_sha256"] == evidence["decoded_sha256"], "Recorded spill decode differs")
        rows.append(dict(role=job["mode"], admitted_gpu_pct=sampled, actual_imports=len(origin["project_files"]),
                         wall_seconds=evidence["wall_seconds"], peak_rss_bytes=evidence["rss_bytes"], **proof))
    check(len(pids) == 4 and previous < datetime.fromisoformat(locks[1]["utc"])
          and raw["matrix"]["exact_native_streamed_resume"] is True
          and raw["matrix"]["exact_corrected_spill_preview"] is True, "Installed M4 gates differ")
    return dict(phase=344, status="VERIFIED", report_sha256=digest(report), wheel_sha256=WHEEL,
                cpu_receipt_sha256=CPU, source_profile_sha256=PROFILE, source_tree=profile["source_tree"],
                prior_safe_refusal=first_attempt, distinct_fresh_cli_processes=2, rows=rows)


def source_inventory_acceptable(profile, cpu):
    return (len(profile["source_inventory"]) == 23 and cpu["source_inventory"] == profile["source_inventory"]
            and len(cpu["passed_tests"]) == 40 and cpu["builds"] == 2
            and cpu["probe_sha256"] == digest(HERE / "phase344_origin_probe.py"))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("report", "refused", "wheel", "out"):
        cli.add_argument("--" + name, type=Path, required=True)
    args = cli.parse_args()
    result = audit(args.report, args.refused, args.wheel)
    with args.out.open("x") as stream:
        json.dump(result, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
