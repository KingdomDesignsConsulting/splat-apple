"""Reopen the exact-cap render and above-cap refusal without importing MLX."""

import argparse
from datetime import datetime
from hashlib import sha256
import json
import os
from pathlib import Path

import numpy as np
from PIL import Image

from audit_phase345_347_process_outputs import check, covered_source, digest, gate, read
from mlx_gs import preview_checkpoint as preview
from mlx_gs.training import gradient_reference as oracle
from mlx_gs.training.practical_checkpoint import FIELDS

HERE = Path(__file__).resolve().parent
TREE = "d3dad5bef638b9403f6f10bf08f8307f25e3030a"
PROOF_SHA = "fc2fe02307b322961791e937bae4cdbaa38b9b12044356f588f3d0c41080c6e4"
REFUSAL = "Preview failed: Actual training tile list exceeds the two-million interaction budget"


def interaction_count(params, camera):
    w, h = camera["size"]
    center, inverse, _, _ = oracle.project([params[name].astype(np.float64) for name in FIELDS],
                                           np.asarray(camera["w2c"]), camera["intrinsics"])
    sigma = np.linalg.eigvalsh(np.linalg.inv(inverse))[:, 1]
    radius = np.ceil(3 * np.sqrt(sigma)).clip(0, 1000)
    bounds = np.asarray([w // 16 - 1, h // 16 - 1])
    left = np.floor((center - radius[:, None]) / 16).astype(int).clip(0, bounds)
    right = np.floor((center + radius[:, None]) / 16).astype(int).clip(0, bounds)
    footprint = right - left + 1
    check(np.all(params["means"][:, 2] == 1) and np.all(footprint[:-1] == [22, 15]),
          "Broad-row projected shape differs")
    return int(footprint.prod(axis=1).sum()), footprint[-1].tolist()


def audit(report):
    proof_file = HERE / "phase351_preview_capacity_cpu_readback.json"
    proof = read(proof_file)
    raw = read(report)
    folder = report.with_name(report.stem + "_artifacts").resolve(strict=True)
    manifest, locks = raw["manifest"], raw["lock_events"]
    check(digest(proof_file) == PROOF_SHA and proof["status"] == "PASS" and
          raw["phase"] == manifest["phase"] == "351" and raw["status"] == "PASS" and
          raw["reused"] == 0 and raw["executed_verified"] == len(raw["workers"]) == 2 and
          raw["matrix"]["dataset_reads"] == 0 and manifest == read(folder / "manifest.json") and
          read(folder / "wheel_cache_manifest.json") == read(HERE / "wheels.json") and
          [row["event"] for row in locks] == ["acquired", "owner_closed"] and
          locks[0]["pid"] == locks[-1]["pid"], "Capacity manifest or lease provenance differs")
    covered_source(manifest, TREE)
    cases, pids, admission = {}, set(), []
    previous = datetime.fromisoformat(locks[0]["utc"])
    for entry, job in zip(raw["workers"], manifest["jobs"], strict=True):
        mode, base = job["mode"], folder / entry["name"]
        worker_file = base.with_suffix(".json")
        worker, marker = read(worker_file), read(base.with_suffix(".checkpoint.json"))
        result = worker["result"]
        model, request = (base.with_suffix(".fixture") / name for name in ("model.splat", "preview.json"))
        expected = proof["cases"][mode]
        descriptor, header, params = preview.load_preview(request, expected["descriptor_sha256"], model)
        expected_count, last = interaction_count(params, descriptor["camera"])
        check(digest(model) == expected["model_sha256"] and expected_count == job["interactions"] == expected["interactions"]
              and last == expected["final_row_tiles"] and header["population"] == expected["population"] == 6061
              and descriptor["renderer"] == preview.KEYFIX_RENDERER and result["fixture"] == expected
              and worker == entry["result"] and marker == entry["checkpoint"] and worker["job"] == marker["job"] == job
              and marker["manifest"] == manifest and marker["report_sha"] == digest(worker_file)
              and marker["log_sha"] == digest(base.with_suffix(".log"))
              and worker["dependency_inventory_sha"] == raw["runtime_dependency_sha256"]
              and result == raw["matrix"]["rows"][mode] and result["lease_inherited"] is True
              and marker["returncode"] == 0 and worker["status"] == "PASS"
              and result["rss_bytes"] > 0 and result["wall_seconds"] > 0, "Worker and authenticated fixture differ")
        stdout, stderr = base.with_suffix(".stdout.json"), base.with_suffix(".stderr.log")
        check(all(digest(path) == result[key] == worker["output_checksums"][key] for key, path in (
            ("stdout_sha256", stdout), ("stderr_sha256", stderr))), "Literal CLI log digests differ")
        admission.extend(gate(marker))
        begin = datetime.fromisoformat(marker["gate"]["confirmations"][0]["utc"])
        end = datetime.fromisoformat(marker["completed_utc"])
        check(previous < begin < end, "Two renderer admissions overlap")
        previous = end
        pids.update([result["worker_pid"], result["cli_pid"]])
        output = base.with_suffix(".private")
        case = dict(cpu_interactions=expected_count, process_rss_bytes=result["rss_bytes"],
                    process_wall_seconds=result["wall_seconds"], child_exit_code=result["returncode"])
        if mode == "at-cap":
            receipt, png = read(output / "receipt.json"), output / "preview.png"
            with Image.open(png) as image:
                check(image.mode == "RGB" and list(image.size) == proof["size"], "Decoded image size or mode differs")
                rgb = np.asarray(image)
            decoded = sha256(rgb.tobytes()).hexdigest()
            check(receipt == read(stdout) and receipt["status"] == "PASS" and not stderr.read_bytes()
                  and result["returncode"] == 0 and receipt["render"]["interactions"] == expected_count == 2_000_000
                  and np.all(rgb == proof["expected_rgb"]) and decoded == result["decoded_sha256"]
                  and receipt["descriptor_sha256"] == expected["descriptor_sha256"]
                  and receipt["checkpoint_sha256"] == expected["model_sha256"]
                  and digest(output / "receipt.json") == result["receipt_sha256"] == worker["output_checksums"]["receipt_sha256"]
                  and digest(png) == receipt["png_sha256"] == result["png_sha256"], "Actual at-cap preview differs")
            case.update(native_interactions=expected_count, decoded_rgb_sha256=decoded, png_sha256=digest(png),
                        frame_sha256=receipt["frame_sha256"], all_rgb_pixels_correct=True)
        else:
            check(mode == "over-cap" and expected_count == 2_000_020 and result["returncode"] == 1
                  and stdout.read_bytes() == b"" and stderr.read_text().strip() == REFUSAL == result["error"]
                  and result["output_created"] is False and not os.path.lexists(output),
                  "Over-cap CLI did not fail closed with no output")
            case.update(output_created=False, exact_refusal=REFUSAL)
        cases[mode] = case
    check(previous < datetime.fromisoformat(locks[-1]["utc"]) and len(pids) == 4
          and max(admission) == raw["peak_admitted_pct"], "Final renderer lease or distinct PID evidence differs")
    return dict(phase=351, status="VERIFIED", report_sha256=digest(report), source_git_tree=TREE,
                cpu_proof_sha256=PROOF_SHA, gpu_admission_percent=admission, cases=cases)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    result = audit(args.report)
    with args.out.open("x") as stream:
        stream.write(json.dumps(result, indent=2, sort_keys=True) + "\n")
