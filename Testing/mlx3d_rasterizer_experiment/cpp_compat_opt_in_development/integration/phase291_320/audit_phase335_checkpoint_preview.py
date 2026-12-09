"""Verify the protected preview artifacts and publish source-safe compatibility evidence."""

import argparse
import json
from pathlib import Path
import sys

from PIL import Image

from audit_phase323_independent_resume import check, digest, read
from audit_phase332_kitchen_archive_replay import gate

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from run_phase335_checkpoint_preview_smoke import STAGE, fixtures, summarize


def audit(report):
    raw = read(report)
    directory = report.with_name(report.stem + "_artifacts").resolve(strict=True)
    manifest = raw["manifest"]
    lease = raw["lock_events"]
    check(raw["status"] == "PASS" and raw["phase"] == manifest["phase"] == STAGE and
          raw["executed_verified"] == len(raw["workers"]) == 2 and raw["reused"] == 0 and
          manifest == read(directory / "manifest.json") and
          all(digest(HERE.parent / key) == value for key, value in manifest["scripts"].items()) and
          read(directory / "wheel_cache_manifest.json") == read(HERE / "wheels.json") and
          [row["event"] for row in lease] == ["acquired", "owner_closed"] and lease[0]["pid"] == lease[1]["pid"],
          "Preview physical receipt is incomplete or its source identities differ")
    admissions = []
    for entry, (job, payload, _) in zip(raw["workers"], fixtures(STAGE), strict=True):
        name = f'real_kitchen-preview_256x192_{job["block"]}_{job["mode"]}'
        path = directory / f"{name}.json"
        worker, marker = read(path), read(path.with_suffix(".checkpoint.json"))
        check(name == entry["name"] and worker == entry["result"] and marker == entry["checkpoint"] and
              worker["job"] == marker["job"] == job and marker["manifest"] == manifest and
              worker["status"] == "PASS" and marker["returncode"] == 0 and
              marker["report_sha"] == digest(path) and marker["log_sha"] == digest(path.with_suffix(".log")) and
              worker["dependency_inventory_sha"] == raw["runtime_dependency_sha256"], "Preview worker differs")
        admissions.extend(gate(marker))
        preview = path.with_suffix(".preview")
        png = preview / "preview.png"
        receipt_path = preview / "receipt.json"
        descriptor = directory / f'{job["mode"]}.descriptor.json'
        receipt, comparison = read(receipt_path), worker["result"]
        check(payload == descriptor.read_text() and digest(descriptor) == job["descriptor_sha256"] and
              digest(png) == receipt["png_sha256"] == comparison["png_sha256"] and
              digest(receipt_path) == comparison["receipt_sha256"] and
              worker["output_checksums"] == {key: comparison[key] for key in
                                             ("frame_sha256", "png_sha256", "receipt_sha256")} and
              comparison["exact_forward"] and comparison["exact_png"] and
              all(receipt[key] == comparison[key] for key in ("renderer", "role", "step", "population",
                  "frame_sha256", "descriptor_sha256", "checkpoint_sha256", "size", "camera_id")) and
              receipt["mode"] == "preview" and receipt["render"]["interactions"] == comparison["interactions"],
              "Public output or parity receipts differ")
        with Image.open(png) as image:
            check(image.mode == "RGB" and image.size == (256, 192), "Preview PNG dimensions differ")
            image.load()
    result = summarize(raw["workers"], STAGE)
    check(result == raw["matrix"], "Public preview summary differs")
    return dict(status="VERIFIED", phase=335, report_sha256=digest(report),
                max_gpu_admission_pct=max(admissions), result=result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.report)
    with args.out.open("x") as file:
        json.dump(result, file, indent=2, sort_keys=True, allow_nan=False)
        file.write("\n")
