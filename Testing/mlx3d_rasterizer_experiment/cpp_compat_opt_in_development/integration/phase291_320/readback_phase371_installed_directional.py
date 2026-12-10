"""Reopen Phase 371 package, native checkpoints, origins, picture and verified CPU PLY."""
import argparse
from datetime import datetime
from hashlib import sha256
from pathlib import Path
import sys
from unittest.mock import patch

from PIL import Image

DOC = Path(__file__).resolve().parent
sys.path.insert(0, str(DOC.parent))
import run_phase371_installed_directional as native
from qualification_common import ROOT, digest, write_report

sys.path.insert(0, str(ROOT))
from audit_phase332_kitchen_archive_replay import gate
from audit_phase344_installed_v2 import verify_origin
from mlx_gs.training import practical_checkpoint as codec
from readback_phase359_installed_workflow import verify_ply

read = native.cpu.prior.read
check = native.cpu.require


def native_rows(raw, artifact, source):
    jobs = native.jobs(native.STAGE)
    manifest, locks = raw["manifest"], raw["lock_events"]
    check(raw["status"] == "PASS" and raw["phase"] == native.STAGE and raw["executed_verified"] == 3 and
          raw["reused"] == 0 and len(raw["workers"]) == 3 and raw["matrix"]["installed_wheel_sha256"] == native.WHEEL and
          raw["matrix"]["source_profile_sha256"] == native.PROFILE and
          all(raw["matrix"][flag] is True for flag in ("active_first_step_matched", "exact_scheduled_edit_resume",
                                                       "exact_corrected_preview")) and
          manifest == read(artifact / "manifest.json") and manifest["jobs"] == jobs and
          all(digest(DOC.parent / name) == checksum for name, checksum in manifest["scripts"].items()) and
          read(artifact / "wheel_cache_manifest.json") == read(DOC / "wheels.json") and
          [record["event"] for record in locks] == ["acquired", "owner_closed"] and locks[0]["pid"] == locks[-1]["pid"],
          "Native directory, source records or shared lease differ")
    previous = datetime.fromisoformat(locks[0]["utc"])
    rows, pids, outputs = [], set(), {}
    for entry, job in zip(raw["workers"], jobs, strict=True):
        role, name = job["mode"], native.label(job)
        path = artifact / (name + ".json")
        worker, checkpoint = read(path), read(path.with_suffix(".checkpoint.json"))
        evidence = worker["result"]
        out = path.with_suffix(".private")
        origin_path = path.with_suffix(".origin.json")
        origin = read(origin_path)
        result = read(out / "receipt.json")
        checksums = dict(receipt_sha256=digest(out / "receipt.json"), origin_sha256=digest(origin_path),
                         stdout_sha256=digest(path.with_suffix(".stdout.json")),
                         stderr_sha256=digest(path.with_suffix(".stderr.log")))
        check(entry == dict(name=name, result=worker, checkpoint=checkpoint) and
              worker["job"] == checkpoint["job"] == job and worker["status"] == "PASS" and
              checkpoint["manifest"] == manifest and checkpoint["report_sha"] == digest(path) and
              checkpoint["log_sha"] == digest(path.with_suffix(".log")) and
              worker["dependency_inventory_sha"] == raw["runtime_dependency_sha256"] and
              Path(checkpoint["original"]).resolve() == artifact and
              checkpoint["returncode"] == evidence["returncode"] == 0 and evidence["lease_inherited"] is True and
              raw["matrix"]["rows"][role] == evidence and checksums == worker["output_checksums"] and
              all(evidence[k] == v for k, v in checksums.items()) and evidence["origin"] == origin and
              evidence["result"] == result == read(path.with_suffix(".stdout.json")) and
              evidence["wall_seconds"] > 0 and evidence["rss_bytes"] > 0, "Native worker receipt evidence differs")
        samples = gate(checkpoint)
        start = datetime.fromisoformat(checkpoint["gate"]["confirmations"][0]["utc"])
        stop = datetime.fromisoformat(checkpoint["completed_utc"])
        check(previous < start < stop, "Native worker admissions overlap")
        previous = stop
        pids.update((evidence["worker_pid"], evidence["cli_pid"]))
        module = native.cpu.RENDER if role == "preview" else native.cpu.TRAIN
        required = native.PREVIEW_REQUIRED if role == "preview" else native.TRAIN_REQUIRED
        verify_origin(origin, source, module, required)
        rows.append(dict(role=role, wall_seconds=evidence["wall_seconds"], peak_rss_bytes=evidence["rss_bytes"],
                         actual_imports=len(origin["project_files"]), admitted_gpu_pct=samples))
        outputs[role] = out
    check(len(pids) == 6 and previous < datetime.fromisoformat(locks[-1]["utc"]) and
          raw["peak_admitted_pct"] == max(q for row in rows for q in row["admitted_gpu_pct"]),
          "Distinct process or sampled GPU evidence differs")
    return rows, outputs


def audit(report, wheel, private):
    raw = read(report)
    artifact = report.with_name(report.stem + "_artifacts").resolve(strict=True)
    profile = native.package.profile()
    cpu_receipt = read(DOC / native.CPU_NAME)
    with patch.object(native.cpu.earlier, "package", native.package):
        native.cpu.earlier.verify_archive(wheel)
    check(digest(wheel) == native.WHEEL and cpu_receipt["wheel_sha256"] == native.WHEEL and
          cpu_receipt["status"] == "PASS" and len(cpu_receipt["passed_tests"]) == 67 and
          len(cpu_receipt["cross_identity_restore"]) == 6 and len(cpu_receipt["positive_restore"]) == 4,
          "Offline wheel or strict CPU validation differs")
    rows, installed = native_rows(raw, artifact, profile["source_inventory"])
    fixture, qualified, _, _ = native.fixture(private)
    active = installed["active-first-step"]
    model = active / "model.splat"
    active_header, active_arrays = codec.load(model, fixture["identity"])
    proof = read(qualified["active-proof"]["active"])
    mean = sha256(active_arrays["parameter_means"][713].tobytes()).hexdigest()
    moment = sha256(active_arrays["m_means"][713].tobytes()).hexdigest()
    check(model.read_bytes() == qualified["active-proof"]["model"].read_bytes() and active_header["steps"] == 1 and
          mean == proof["applied_selected_row_bits_sha256"] and moment == proof["selected_mean_moment_sha256"] and
          read(active / "receipt.json")["view_indices"] == [0], "Installed selected-row result differs")
    resumed = installed["resumed"]
    model = resumed / "model.splat"
    preview = resumed / "preview.json"
    header, arrays = codec.load(model, fixture["identity"])
    original, expected = codec.load(qualified["reference"]["model"], fixture["identity"])
    receipt = read(resumed / "receipt.json")
    check(model.read_bytes() == qualified["reference"]["model"].read_bytes() and
          preview.read_bytes() == qualified["resumed"]["preview"].read_bytes() and header == original and
          header["steps"] == 121 and set(arrays) == set(expected) and len(arrays) == 19 and
          all(value.tobytes() == expected[key].tobytes() for key, value in arrays.items()) and
          receipt["start_step"] == 119 and receipt["view_indices"] == [1, 0] and
          len(receipt["events"]) == 1 and receipt["events"][0]["step"] == 120, "Installed exact restart or edit differs")
    png = installed["preview"] / "preview.png"
    with Image.open(png) as image:
        check(image.mode == "RGB" and list(image.size) == fixture["size"], "Installed corrected image shape differs")
        decoded = sha256(image.tobytes()).hexdigest()
    rendered = read(installed["preview"] / "receipt.json")
    check(png.read_bytes() == qualified["preview"]["png"].read_bytes() and
          decoded == profile["artifacts"]["preview"]["decoded"] and
          rendered["checkpoint_sha256"] == digest(model) and rendered["descriptor_sha256"] == digest(preview),
          "Installed corrected preview or active source binding differs")
    ply = private / "ply/model.ply"
    exported = read(private / "ply/receipt.json")
    payload = verify_ply(ply, header["population"], arrays)
    check(exported == cpu_receipt["preview_export"]["valid_export"]["receipt"] and
          exported["checkpoint_sha256"] == digest(model) and exported["descriptor_sha256"] == digest(preview) and
          exported["ply_sha256"] == digest(ply) and payload == 4096 * 68, "CPU installed PLY state differs")
    return dict(phase=371, status="VERIFIED", source_tree=profile["source_tree"], github_commit=profile["github_commit"],
                wheel_sha256=digest(wheel), report_sha256=digest(report), cpu_receipt_sha256=native.CPU,
                modules=30, installed_cpu_regressions=67, native_processes=3, peak_admitted_pct=raw["peak_admitted_pct"],
                rows=rows, active_camera="train-0049", active_array_row=713,
                active_checkpoint_sha256=digest(active / "model.splat"), active_mean_sha256=mean, active_mean_moment_sha256=moment,
                endpoint_checkpoint_sha256=digest(model), exact_endpoint_tensors=19, population_event=receipt["events"][0],
                png_sha256=digest(png), decoded_rgb_sha256=decoded, ply_sha256=digest(ply), ply_payload_bytes=payload)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("report", "wheel", "cpu-private", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    write_report(args.out, audit(args.report, args.wheel, args.cpu_private))
