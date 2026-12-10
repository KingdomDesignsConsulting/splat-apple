"""Read back the physical versioned preview, including an independent CPU pixel check."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image

from audit_phase323_independent_resume import check, digest, read
from audit_phase332_kitchen_archive_replay import gate

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from mlx_gs import preview_checkpoint as preview
from phase340_preview_fixture import expected_frame
from run_phase140_143 import label
from run_phase340_corrected_preview import ATOL, STAGE, jobs


def check_debug_frame(folder, fixture, name, version, proposal):
    model = folder / fixture / f"{fixture}.splat"
    descriptor = folder / fixture / f"{fixture}-v{version}.json"
    source, header, params = preview.load_preview(descriptor, proposal["descriptor_sha256"], model)
    output = folder / name
    png = output / "preview.png"
    receipt_path = output / "receipt.json"
    receipt = read(receipt_path)
    expected = expected_frame(params, source["camera"])
    with Image.open(png) as im:
        check(im.mode == "RGB" and im.size == (32, 16), "Preview format or dimensions differ")
        rgb = np.array(im)
    check(float(np.max(np.abs(rgb.astype(np.float64) / 255 - expected))) <= 1 / 255 + ATOL and
          int(rgb[8, 8, 1]) == int(rgb[8, 24, 0]) == 100 and
          sha256(rgb.tobytes()).hexdigest() == proposal["decoded_sha256"] and
          digest(model) == proposal["checkpoint_sha256"] and digest(descriptor) == proposal["descriptor_sha256"] and
          digest(png) == proposal["png_sha256"] and digest(receipt_path) == proposal["receipt_sha256"] and
          all(receipt[key] == proposal[key] for key in ("version", "renderer", "frame_sha256", "png_sha256",
              "descriptor_sha256", "checkpoint_sha256")) and
          receipt["identity"] == header["identity"] and receipt["render"]["interactions"] == proposal["interactions"] == 2 and
          0 <= proposal["oracle_max_abs"] <= ATOL, "Preview source, CPU oracle or native frame evidence differs")


def audit(report):
    raw = read(report)
    directory = report.with_name(report.stem + "_artifacts").resolve(strict=True)
    manifest = read(directory / "manifest.json")
    lease = raw["lock_events"]
    check(raw["status"] == "PASS" and raw["phase"] == manifest["phase"] == STAGE and
          raw["executed_verified"] == len(raw["workers"]) == 1 and raw["reused"] == 0 and manifest == raw["manifest"] and
          all(digest(HERE.parent / path) == sha for path, sha in manifest["scripts"].items()) and
          read(directory / "wheel_cache_manifest.json") == read(HERE / "wheels.json") and
          [item["event"] for item in lease] == ["acquired", "owner_closed"] and lease[0]["pid"] == lease[1]["pid"],
          "Versioned preview physical manifest differs")
    job, = jobs(STAGE)
    name = label(job)
    path = directory / f"{name}.json"
    worker, marker = read(path), read(path.with_suffix(".checkpoint.json"))
    check(raw["workers"][0] == dict(name=name, result=worker, checkpoint=marker) and
          job == worker["job"] == marker["job"] and marker["manifest"] == manifest and
          marker["returncode"] == 0 and marker["report_sha"] == digest(path) and
          marker["log_sha"] == digest(path.with_suffix(".log")) and worker["status"] == "PASS" and
          worker["dependency_inventory_sha"] == raw["runtime_dependency_sha256"], "Versioned preview worker differs")
    gpu = gate(marker)
    out = path.with_suffix(".private")
    result = worker["result"]
    check(result == raw["matrix"] and result["dataset_reads"] == 0 and result["oracle_tolerance"] == ATOL,
          "Versioned preview receipt summarizes a different run")
    ordinary, corrected, legacy = (result[k] for k in ("ordinary", "spill_corrected", "legacy_spill"))
    for version in (1, 2):
        check_debug_frame(out, "ordinary", f"ordinary-v{version}", version, ordinary[str(version)])
    check_debug_frame(out, "spill", "spill-v2-corrected", 2, corrected)
    check(not (out / "spill-v1-rejected").exists() and legacy["output_created"] is False and legacy["returncode"] == 1 and
          legacy["checkpoint_sha256"] == corrected["checkpoint_sha256"] and
          legacy["descriptor_sha256"] == digest(out / "spill/spill-v1.json") and
          "Legacy packed depth key exceeds its preview bounds" in legacy["error"] and
          all(ordinary["1"][k] == ordinary["2"][k] for k in ("frame_sha256", "png_sha256", "decoded_sha256")) and
          worker["output_checksums"] == dict(ordinary_v1=ordinary["1"]["receipt_sha256"],
              ordinary_v2=ordinary["2"]["receipt_sha256"], spill_corrected=corrected["receipt_sha256"]),
          "Versioned depth pair differs")
    return dict(phase=340, status="VERIFIED", report_sha256=digest(report), gpu_admission_pct=gpu, dataset_reads=0,
                ordinary_exact_v1_v2=True, legacy_spill_rejected=True, legacy_published_artifacts=False,
                corrected_interactions=corrected["interactions"], green_center=corrected["green_center"],
                red_center=corrected["red_center"], corrected_oracle_max_abs=corrected["oracle_max_abs"],
                corrected_frame_sha256=corrected["frame_sha256"], corrected_png_sha256=corrected["png_sha256"],
                ordinary_frame_sha256=ordinary["1"]["frame_sha256"], oracle_tolerance=ATOL)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.report)
    with args.out.open("x") as file:
        json.dump(result, file, indent=2, sort_keys=True, allow_nan=False)
        file.write("\n")
