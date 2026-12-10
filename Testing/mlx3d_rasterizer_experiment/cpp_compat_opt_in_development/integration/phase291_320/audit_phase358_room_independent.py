"""Reopen the prepared Room checkpoint, exposure and corrected PNG evidence."""

import argparse
from datetime import datetime
import json
from pathlib import Path

from audit_phase345_347_process_outputs import (
    check, common_case, covered_source, digest, gate, read,
)
from mlx_gs.training.keyfix_identity import checkpoint_identity

HERE = Path(__file__).resolve().parent
TREE = "b7f22605c3bde82cfd74ee6bdbf4e0cfaffd9ef7"
PROOF = "1a0f9c4290270700915e756f71347e2a157efea8ff2275b7ab7aca628e30a9b1"
MODES = ("reference", "before-edit", "resumed", "preview")


def audit(path, fixture):
    raw = read(path)
    manifest, locks = raw["manifest"], raw["lock_events"]
    folder = path.with_name(path.stem + "_artifacts").resolve(strict=True)
    check(raw["status"] == "PASS" and raw["phase"] == manifest["phase"] == "358"
          and raw["reused"] == 0 and raw["executed_verified"] == len(raw["workers"]) == 4
          and manifest == read(folder / "manifest.json")
          and read(folder / "wheel_cache_manifest.json") == read(HERE / "wheels.json")
          and [item["event"] for item in locks] == ["acquired", "owner_closed"]
          and locks[0]["pid"] == locks[-1]["pid"], "Room source, dependencies or lease differs")
    covered_source(manifest, TREE)
    cpu_path = HERE / "phase358_room_cpu_readback.json"
    cpu, matrix = read(cpu_path), raw["matrix"]
    model = fixture / "packed"
    spec_path = model / "descriptor.json"
    spec = read(spec_path)
    expected_identity = checkpoint_identity(digest(spec_path))
    check(digest(cpu_path) == PROOF == matrix["private_fixture_sha256"] and cpu["status"] == "PASS"
          and cpu["original_room_quality_gate"] == "INCOMPLETE_251_OF_255"
          and digest(spec_path) == cpu["corrected_descriptor_sha256"]
          and digest(model / "receipt.json") == cpu["authored_receipt_sha256"]
          and digest(model / "prepared/manifest.json") == cpu["storage_manifest_sha256"]
          and digest(fixture / "protocol.json") == cpu["protocol_sha256"]
          and matrix["dev_reads"] == matrix["final_reads"] == matrix["raw_source_image_reads"] == 0
          and spec["size"] == [384, 256] and spec["version"] == 3 and len(spec["views"]) == 251
          and all(row["role"] == "train" for row in spec["views"]), "Room training scope, pose proof or fixture differs")

    prior = datetime.fromisoformat(locks[0]["utc"])
    rows, pids, readings = [], set(), []
    for mode, entry, job, summary in zip(MODES, raw["workers"], manifest["jobs"], matrix["rows"], strict=True):
        prefix = folder / entry["name"]
        worker_file = prefix.with_suffix(".json")
        worker = read(worker_file)
        marker = read(prefix.with_suffix(".checkpoint.json"))
        output = prefix.with_suffix(".private")
        receipt = read(output / "receipt.json")
        expected_hashes = dict(receipt_sha256=digest(output / "receipt.json"),
                               stdout_sha256=digest(prefix.with_suffix(".stdout.json")),
                               stderr_sha256=digest(prefix.with_suffix(".stderr.log")))
        check(entry["result"] == worker and entry["checkpoint"] == marker
              and marker["job"] == worker["job"] == job and job["mode"] == mode and job["gpu_ceiling"] == 15
              and marker["manifest"] == manifest and marker["report_sha"] == digest(worker_file)
              and marker["log_sha"] == digest(prefix.with_suffix(".log")) and marker["returncode"] == 0
              and summary == worker["result"] and summary["returncode"] == 0 and summary["lease_inherited"] is True
              and worker["status"] == receipt["status"] == "PASS"
              and receipt == read(prefix.with_suffix(".stdout.json")) and receipt["identity"] == expected_identity
              and job["descriptor_sha256"] == cpu["corrected_descriptor_sha256"]
              and all(summary[k] == worker["output_checksums"][k] == v for k, v in expected_hashes.items()),
              "Retained Room process evidence differs")
        readings.extend(gate(marker))
        begin = datetime.fromisoformat(marker["gate"]["confirmations"][0]["utc"])
        end = datetime.fromisoformat(marker["completed_utc"])
        check(prior < begin < end and summary["wall_seconds"] > 0 and summary["rss_bytes"] > 0,
              "Room worker timing or admission overlap differs")
        prior = end
        pids.update((summary["worker_pid"], summary["cli_pid"]))
        rows.append((output, receipt, job))
    check(len(pids) == 8 and max(readings) == raw["peak_admitted_pct"] and
          prior < datetime.fromisoformat(locks[-1]["utc"]), "Distinct Room child or terminal GPU evidence differs")

    events = rows[0][1]["events"]
    check(len(events) == 1 and events[0]["step"] == 120, "Missing scheduled Room population edit")
    edit = events[0]
    check(edit["cloned"] + edit["split"] + edit["pruned"] > 0
          and edit["after"] == edit["before"] + edit["cloned"] + edit["split"] - edit["pruned"],
          "Room population edit arithmetic or activity differs")
    case, (_, header, _), _ = common_case(rows, spec, 119, 121, [384, 256], events)
    preview = rows[-1][1]
    check(header["runtime"]["edits"] == 1 and preview["renderer"] == "bounded-sh0-keyfix-v2"
          and preview["camera_id"] == cpu["preview_camera"] and preview["version"] == 2
          and case["decoded_png_sha256"] == matrix["rows"][-1]["decoded_rgb_sha256"],
          "Corrected Room external preview differs")
    return dict(phase=358, status="VERIFIED", source_git_tree=TREE, report_sha256=digest(path),
                measured_role_count=251, original_quality_gate=cpu["original_room_quality_gate"],
                independently_verified_source_files=len(manifest["scripts"]), gpu_admission_percent=readings,
                peak_process_rss_bytes=max(row["rss_bytes"] for row in matrix["rows"]), **case)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--report", type=Path, required=True)
    cli.add_argument("--fixture", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    result = audit(args.report, args.fixture)
    with args.out.open("x") as stream:
        stream.write(json.dumps(result, indent=2, sort_keys=True) + "\n")
