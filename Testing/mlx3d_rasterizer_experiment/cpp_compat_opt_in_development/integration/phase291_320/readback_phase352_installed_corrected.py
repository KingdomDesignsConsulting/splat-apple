"""Reopen Phase 352 worker outputs, model tensors, PNG and origin records on CPU."""
import argparse
from datetime import datetime
from hashlib import sha256
import math
from pathlib import Path
import sys

from PIL import Image

DOC = Path(__file__).resolve().parent
sys.path.insert(0, str(DOC.parent))
import audit_phase352_installed_corrected as cpu
import run_phase352_installed_corrected as native

sys.path.insert(0, str(cpu.ROOT))
from mlx_gs.training import practical_checkpoint as codec
from audit_phase332_kitchen_archive_replay import gate
from audit_phase344_installed_v2 import verify_origin
from qualification_common import digest, write_report

check = cpu.require
read = cpu.prior.read


def resume(out, result, reference):
    pins, files = reference
    model, preview = out / "model.splat", out / "preview.json"
    expected = read(files["resume_receipt"])
    identity = cpu.BACKEND + ":" + pins["descriptor"]
    header, params = codec.load(model, identity)
    other_header, other_params = codec.load(files["endpoint"], identity)
    check(header == other_header and header["steps"] == 121 and len(params) == len(other_params) == 19 and
          set(params) == set(other_params) and all(params[k].tobytes() == other_params[k].tobytes() for k in params) and
          model.read_bytes() == files["endpoint"].read_bytes() and digest(model) == pins["endpoint"] and
          preview.read_bytes() == files["preview_descriptor"].read_bytes() and digest(preview) == pins["preview_descriptor"] and
          set(result) == set(expected) and all(result[k] == v for k, v in expected.items() if k != "training_seconds") and
          result["events"] == [dict(after=4096, before=4096, cloned=53, next_id=4299, pruned=128, split=75, step=120)],
          "Actual installed continuation differs from the retained corrected endpoint or edit")
    return dict(start_step=result["start_step"], step=header["steps"], population=header["population"],
                tensors=19, checkpoint_sha256=digest(model), exact_checkpoint=True, events=result["events"],
                frame_sha256=result["preview_frame_sha256"], interactions=result["preview_interactions"],
                training_seconds=result["training_seconds"], preview_descriptor_sha256=digest(preview))


def preview(out, result, reference):
    pins, files = reference
    png = out / "preview.png"
    with Image.open(png) as image:
        check(image.mode == "RGB" and image.size == (32, 16), "Wrong installed preview layout")
        decoded = sha256(image.tobytes()).hexdigest()
    expected = read(files["preview_receipt"])
    check(png.read_bytes() == files["preview_png"].read_bytes() and digest(png) == pins["preview_png"] and
          decoded == pins["preview_rgb"] and result["frame_sha256"] == pins["preview_frame"] and
          result["renderer"] == cpu.RENDERER and result["step"] == 2 and result["render"]["interactions"] == 128 and
          set(result) == set(expected) and all(result[k] == v for k, v in expected.items() if k != "render"),
          "Actual installed corrected preview diverges from qualified native image")
    return dict(size=[32, 16], step=result["step"], population=result["population"],
                interactions=result["render"]["interactions"], frame_sha256=result["frame_sha256"],
                png_sha256=digest(png), decoded_sha256=decoded, exact_png=True)


def audit(report, wheel, results):
    raw = read(report)
    profile = native.package.profile()
    cpu_file = DOC / native.CPU_RECEIPT
    receipt = read(cpu_file)
    artifacts = report.with_name(report.stem + "_artifacts").resolve(strict=True)
    manifest, locks = raw["manifest"], raw["lock_events"]
    expected_jobs = native.jobs(native.STAGE)
    native.package.frozen_source(profile)
    cpu.verify_archive(wheel)
    check(digest(wheel) == native.WHEEL == receipt["wheel_sha256"] and len(receipt["passed_tests"]) == 46 and
          receipt["builds"] == 2 and raw["status"] == "PASS" and raw["phase"] == native.STAGE and
          raw["reused"] == 0 and raw["executed_verified"] == len(raw["workers"]) == 2 and
          raw["matrix"]["installed_wheel_sha256"] == native.WHEEL and
          raw["matrix"]["exact_source_profile_sha256"] == native.PROFILE and
          raw["matrix"]["exact_corrected_native_resume"] is True and raw["matrix"]["exact_corrected_spill_preview"] is True and
          raw["matrix"]["source_image_reads"] == raw["matrix"]["dev_reads"] == raw["matrix"]["final_reads"] == 0 and
          manifest == read(artifacts / "manifest.json") and manifest["jobs"] == expected_jobs and
          all(digest(DOC.parent / name) == checksum for name, checksum in manifest["scripts"].items()) and
          read(artifacts / "wheel_cache_manifest.json") == read(DOC / "wheels.json") and
          [record["event"] for record in locks] == ["acquired", "owner_closed"] and locks[0]["pid"] == locks[-1]["pid"],
          "Supervisor, sources, wheel or lease evidence differs")
    previous = datetime.fromisoformat(locks[0]["utc"])
    pids, rows = set(), []
    for entry, job in zip(raw["workers"], expected_jobs, strict=True):
        name = native.label(job)
        record_path = artifacts / (name + ".json")
        checkpoint = read(record_path.with_suffix(".checkpoint.json"))
        worker = read(record_path)
        evidence = worker["result"]
        out = record_path.with_suffix(".private")
        origin_path = record_path.with_suffix(".origin.json")
        origin = read(origin_path)
        result = read(out / "receipt.json")
        checksums = dict(receipt_sha256=digest(out / "receipt.json"), origin_sha256=digest(origin_path),
                         stdout_sha256=digest(record_path.with_suffix(".stdout.json")),
                         stderr_sha256=digest(record_path.with_suffix(".stderr.log")))
        check(entry == dict(name=name, result=worker, checkpoint=checkpoint) and worker["job"] == checkpoint["job"] == job and
              manifest == checkpoint["manifest"] and checkpoint["report_sha"] == digest(record_path) and
              checkpoint["log_sha"] == digest(record_path.with_suffix(".log")) and worker["status"] == "PASS" and
              worker["dependency_inventory_sha"] == raw["runtime_dependency_sha256"] and
              checkpoint["returncode"] == evidence["returncode"] == 0 and evidence["lease_inherited"] is True and
              Path(checkpoint["original"]).resolve() == artifacts and raw["matrix"]["rows"][job["mode"]] == evidence and
              result == evidence["result"] == read(record_path.with_suffix(".stdout.json")) and origin == evidence["origin"] and
              checksums == worker["output_checksums"] and all(evidence[k] == v for k, v in checksums.items()) and
              evidence["rss_bytes"] > 0 and math.isfinite(evidence["wall_seconds"]) and evidence["wall_seconds"] > 0,
              "Retained native worker, CLI, origin or resource evidence differs")
        samples = gate(checkpoint)
        start = datetime.fromisoformat(checkpoint["gate"]["confirmations"][0]["utc"])
        stop = datetime.fromisoformat(checkpoint["completed_utc"])
        check(previous < start < stop, "Native worker admissions overlap")
        previous = stop
        pids.update((evidence["worker_pid"], evidence["cli_pid"]))
        required = ["preview_checkpoint.py", "training/bounded_tiles_keyfix.py", "training/keyfix_identity.py",
                    "renderer/projected_metal.py"]
        if job["mode"] == "resumed":
            required.extend(("prepared_train_streamed.py", "prepared_train.py", "training/deterministic_shape_keyfix.py"))
            verify_origin(origin, profile["source_inventory"], cpu.TRAIN, required)
            proof = resume(out, result, cpu.fixture("kitchen", results))
            check(evidence["exact_checkpoint_bytes"] and evidence["exact_preview_descriptor"] and
                  0 < proof["training_seconds"] <= evidence["wall_seconds"], "Installed resume measurements differ")
        else:
            verify_origin(origin, profile["source_inventory"], cpu.RENDER, required)
            proof = preview(out, result, cpu.fixture("spill", results))
            check(evidence["decoded_sha256"] == proof["decoded_sha256"] and evidence["exact_png_bytes"],
                  "Installed spill measurements differ")
        rows.append(dict(role=job["mode"], actual_imports=len(origin["project_files"]), admitted_gpu_pct=samples,
                         wall_seconds=evidence["wall_seconds"], peak_rss_bytes=evidence["rss_bytes"], **proof))
    check(len(pids) == 4 and previous < datetime.fromisoformat(locks[-1]["utc"]) and
          raw["peak_admitted_pct"] == max(value for row in rows for value in row["admitted_gpu_pct"]),
          "Distinct process or terminal GPU evidence differs")
    return dict(phase=352, status="VERIFIED", report_sha256=digest(report), wheel_sha256=digest(wheel),
                source_tree=profile["source_tree"], github_commit=profile["github_commit"],
                source_profile_sha256=digest(native.package.PROFILE), cpu_receipt_sha256=digest(cpu_file),
                installed_cpu_tests=46, fresh_native_processes=2, peak_admitted_pct=raw["peak_admitted_pct"], rows=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--wheel", type=Path, required=True)
    parser.add_argument("--results-dir", type=Path, default=cpu.RESULTS)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    write_report(args.out, audit(args.report, args.wheel, args.results_dir))
