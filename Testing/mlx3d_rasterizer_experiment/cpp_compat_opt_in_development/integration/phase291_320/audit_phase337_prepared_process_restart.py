"""Verify the four fresh public CLI processes and publish a compact readback."""

import argparse
from datetime import datetime
from hashlib import sha256
import json
import math
from pathlib import Path
import sys

from PIL import Image

from audit_phase323_independent_resume import check, digest, read
from audit_phase332_kitchen_archive_replay import gate

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from run_phase140_143 import label
from run_phase337_prepared_process_restart import MODES, STAGE, jobs, parent


def audit(report):
    raw = read(report)
    directory = report.with_name(report.stem + "_artifacts").resolve(strict=True)
    manifest = raw["manifest"]
    lease = raw["lock_events"]
    check(raw["status"] == "PASS" and raw["phase"] == manifest["phase"] == STAGE and
          raw["executed_verified"] == len(raw["workers"]) == 4 and raw["reused"] == 0 and
          manifest == read(directory / "manifest.json") and
          all(digest(HERE.parent / name) == sha for name, sha in manifest["scripts"].items()) and
          read(directory / "wheel_cache_manifest.json") == read(HERE / "wheels.json") and
          [entry["event"] for entry in lease] == ["acquired", "owner_closed"] and lease[0]["pid"] == lease[1]["pid"],
          "Fresh-process runtime and source evidence differs")
    evidence = parent()
    expected = evidence["audit_result"]
    cli, wrappers, output = set(), set(), []
    previous = datetime.fromisoformat(lease[0]["utc"])
    for entry, job in zip(raw["workers"], jobs(STAGE), strict=True):
        mode, name = job["mode"], label(job)
        file = directory / f"{name}.json"
        worker, marker = read(file), read(file.with_suffix(".checkpoint.json"))
        check(entry == dict(name=name, result=worker, checkpoint=marker) and
              worker["job"] == marker["job"] == job and marker["manifest"] == manifest and
              marker["returncode"] == 0 and marker["report_sha"] == digest(file) and
              marker["log_sha"] == digest(file.with_suffix(".log")) and worker["status"] == "PASS" and
              worker["dependency_inventory_sha"] == raw["runtime_dependency_sha256"] and
              Path(marker["original"]).resolve(strict=True) == directory, "Fresh worker receipt differs")
        gpu = gate(marker)
        begin = datetime.fromisoformat(marker["gate"]["confirmations"][0]["utc"])
        end = datetime.fromisoformat(marker["completed_utc"])
        check(previous < begin < end, "Fresh workers had overlapping admissions")
        previous = end
        result = worker["result"]
        check(result == raw["matrix"]["rows"][mode] and result["returncode"] == 0 and
              result["lease_inherited"] is True and result["cli_pid"] not in cli and
              result["worker_pid"] not in wrappers and result["rss_bytes"] > 0 and
              math.isfinite(result["wall_seconds"]) and result["wall_seconds"] > 0,
              "Fresh CLI identity or measurement differs")
        cli.add(result["cli_pid"])
        wrappers.add(result["worker_pid"])
        out = file.with_suffix(".private")
        receipt = read(out / "receipt.json")
        stdout = file.with_suffix(".stdout.json")
        stderr = file.with_suffix(".stderr.log")
        checksums = dict(receipt_sha256=digest(out / "receipt.json"), stdout_sha256=digest(stdout),
                         stderr_sha256=digest(stderr))
        check(receipt == read(stdout) and checksums == worker["output_checksums"] and
              all(result[key] == sha for key, sha in checksums.items()) and
              receipt["checkpoint_sha256"] == result["checkpoint_sha256"], "Public output bytes differ")
        if mode == "preview":
            png = out / "preview.png"
            with Image.open(png) as image:
                check(image.mode == "RGB" and image.size == (256, 192) and
                      sha256(image.tobytes()).hexdigest() == evidence["decoded_rgb_sha256"], "Preview bytes differ")
            check(result["module"] == "mlx_gs.preview_checkpoint" and
                  digest(png) == receipt["png_sha256"] == expected["preview_png_sha256"] and
                  receipt["frame_sha256"] == expected["preview_frame_sha256"], "Preview hashes differ")
        else:
            endpoint = mode != "before-edit"
            check(result["module"] == "mlx_gs.prepared_train" and result["tensor_count"] == 19 and
                  digest(out / "model.splat") == expected["checkpoints"][mode.replace("-", "_")] and
                  digest(out / "preview.json") == receipt["preview_descriptor_sha256"] and
                  receipt["events"] == ([expected["edit"]] if endpoint else []) and
                  (not endpoint or receipt["preview_frame_sha256"] == expected["preview_frame_sha256"]),
                  "Fresh training result differs from the verified Phase 336 output")
        output.append(dict(mode=mode, module=result["module"], wall_seconds=result["wall_seconds"],
                           max_rss_bytes=result["rss_bytes"], admitted_gpu_pct=gpu, **checksums))
    check(len(cli) == len(wrappers) == 4 and not cli & wrappers and
          previous < datetime.fromisoformat(lease[1]["utc"]) and [row["mode"] for row in output] == list(MODES),
          "Physical processes did not complete in the frozen order")
    flags = {key: raw["matrix"][key] for key in
             ("exact_checkpoint", "exact_population_edit", "exact_float32_rgb", "exact_png")}
    check(all(value is True for value in flags.values()) and raw["matrix"]["cli_processes"] == 4 and
          raw["matrix"]["dev_reads"] == raw["matrix"]["final_reads"] == 0, "Restart gates failed")
    return dict(status="VERIFIED", phase=337, report_sha256=digest(report),
                source_phase336_report_sha256=evidence["report_sha256"], cli_processes=len(cli), rows=output,
                **flags, dev_reads=0, final_reads=0, compared_tensors=19,
                max_gpu_admission_pct=max(value for row in output for value in row["admitted_gpu_pct"]),
                checkpoint_sha256=expected["checkpoints"]["resumed"], preview_png_sha256=expected["preview_png_sha256"],
                preview_frame_sha256=expected["preview_frame_sha256"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    result = audit(args.report)
    with args.out.open("x") as stream:
        json.dump(result, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
