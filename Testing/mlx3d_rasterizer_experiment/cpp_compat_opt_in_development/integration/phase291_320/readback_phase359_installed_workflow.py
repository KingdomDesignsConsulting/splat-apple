"""Independently reopen the installed checkpoint, PNG, PLY and serialized evidence."""
import argparse
from datetime import datetime
from hashlib import sha256
from pathlib import Path
import struct
import sys

from PIL import Image

DOC = Path(__file__).resolve().parent
sys.path.insert(0, str(DOC.parent))
import run_phase359_installed_workflow as native
from qualification_common import ROOT, digest, write_report

sys.path.insert(0, str(ROOT))
from audit_phase332_kitchen_archive_replay import gate
from audit_phase344_installed_v2 import verify_origin
from mlx_gs.training import practical_checkpoint as codec

read = native.cpu.prior.read
check = native.cpu.require
PLY_SHA = "1776d3b98b3828e19ddd00569556787b02a56c2355f26da94a7adaa8a5b51a86"


def verify_ply(path, n, arrays):
    fields = ("x", "y", "z", "nx", "ny", "nz", "f_dc_0", "f_dc_1", "f_dc_2", "opacity",
              "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3")
    header, payload = path.read_bytes().split(b"end_header\n", 1)
    check(header.decode().splitlines() == ["ply", "format binary_little_endian 1.0", f"element vertex {n}",
                                           *("property float " + key for key in fields)] and len(payload) == n * 68,
          "Installed PLY header or row count differs")
    for i, actual in enumerate(struct.iter_unpack("<17I", payload)):
        row = []
        for name in ("means", "sh_coeffs", "opacities", "scales", "quaternions"):
            param = arrays["parameter_" + name][i]
            row.extend(struct.unpack(f"<{param.size}I", param.tobytes()))
            if name == "means":
                row.extend((0, 0, 0))
        check(actual == tuple(row), "Installed exact PLY bits differ at row " + str(i))
    return len(payload)


def verify_worker(artifact, raw, item, job, source, previous):
    name = native.label(job)
    path = artifact / (name + ".json")
    receipt, marker = read(path), read(path.with_suffix(".checkpoint.json"))
    output = path.with_suffix(".private")
    trace = path.with_suffix(".origin.json")
    origin = read(trace)
    result = receipt["result"]
    checksums = dict(receipt_sha256=digest(output / "receipt.json"), origin_sha256=digest(trace),
                     stdout_sha256=digest(path.with_suffix(".stdout.json")),
                     stderr_sha256=digest(path.with_suffix(".stderr.log")))
    check(item == dict(name=name, result=receipt, checkpoint=marker) and receipt["job"] == marker["job"] == job and
          marker["manifest"] == raw["manifest"] and marker["report_sha"] == digest(path) and
          marker["log_sha"] == digest(path.with_suffix(".log")) and
          receipt["dependency_inventory_sha"] == raw["runtime_dependency_sha256"] and
          receipt["status"] == "PASS" and marker["returncode"] == result["returncode"] == 0 and
          result["lease_inherited"] is True and Path(marker["original"]).resolve() == artifact and
          raw["matrix"]["rows"][job["mode"]] == result and read(output / "receipt.json") == result["result"] ==
          read(path.with_suffix(".stdout.json")) and origin == result["origin"] and checksums == receipt["output_checksums"] and
          all(result[k] == v for k, v in checksums.items()) and result["wall_seconds"] > 0 and result["rss_bytes"] > 0,
          "Retained worker log, receipt, origin or process evidence differs")
    admissions = gate(marker)
    begin = datetime.fromisoformat(marker["gate"]["confirmations"][0]["utc"])
    end = datetime.fromisoformat(marker["completed_utc"])
    check(previous < begin < end, "Serialized M4 command intervals overlap")
    if job["mode"] == "spill-preview":
        verify_origin(origin, source, native.earlier.RENDER, native.PREVIEW_REQUIRED)
    else:
        verify_origin(origin, source, native.earlier.TRAIN, native.TRAIN_REQUIRED)
    return end, (result["worker_pid"], result["cli_pid"]), dict(
        role=job["mode"], admitted_gpu_pct=admissions, actual_imports=len(origin["project_files"]),
        wall_seconds=result["wall_seconds"], peak_rss_bytes=result["rss_bytes"])


def audit(report, exported, wheel, private):
    raw = read(report)
    post = read(exported)
    locks = raw["lock_events"]
    artifact = report.with_name(report.stem + "_artifacts").resolve(strict=True)
    jobs = native.jobs(native.STAGE)
    native.cpu.verify_archive(wheel)
    package = native.package.profile()
    check(digest(wheel) == native.WHEEL and raw["status"] == post["status"] == "PASS" and raw["phase"] == native.STAGE and
          raw["reused"] == 0 and raw["executed_verified"] == len(raw["workers"]) == 4 and
          raw["manifest"] == read(artifact / "manifest.json") and raw["manifest"]["jobs"] == jobs and
          all(digest(DOC.parent / name) == checksum for name, checksum in raw["manifest"]["scripts"].items()) and
          read(artifact / "wheel_cache_manifest.json") == read(DOC / "wheels.json") and
          [record["event"] for record in locks] == ["acquired", "owner_closed"] and locks[0]["pid"] == locks[-1]["pid"] and
          raw["matrix"]["installed_wheel_sha256"] == post["installed_wheel_sha256"] == native.WHEEL and
          post["raw_native_report_sha256"] == digest(report) and raw["matrix"]["source_photo_reads"] ==
          raw["matrix"]["development_reads"] == raw["matrix"]["final_reads"] == 0 and
          raw["matrix"]["exact_cross_process_checkpoint"] is True and raw["matrix"]["exact_corrected_preview"] is True,
          "Native, post-lease CPU or selected source evidence differs")
    previous = datetime.fromisoformat(locks[0]["utc"])
    rows, native_pids = [], set()
    for item, job in zip(raw["workers"], jobs, strict=True):
        previous, pids, row = verify_worker(artifact, raw, item, job, package["source_inventory"], previous)
        native_pids.update(pids)
        rows.append(row)
    check(len(native_pids) == 8 and previous < datetime.fromisoformat(locks[-1]["utc"]) and
          raw["peak_admitted_pct"] == max(x for row in rows for x in row["admitted_gpu_pct"]),
          "Native GPU admission or worker identity differs")

    proof, archives, actual_input, _ = native.fixture(private)
    direct = native.output_path(artifact, "reference")
    resumed = native.output_path(artifact, "resumed")
    prefix = native.output_path(artifact, "prefix")
    rendered = native.output_path(artifact, "spill-preview")
    models = [codec.load(folder / "model.splat", native.earlier.BACKEND + ":" + digest(actual_input))
              for folder in (direct, resumed)]
    check(digest(direct / "model.splat") == digest(resumed / "model.splat") == proof["endpoint"] and
          (direct / "model.splat").read_bytes() == (resumed / "model.splat").read_bytes() == archives["endpoint"].read_bytes() and
          digest(prefix / "model.splat") == proof["before"] and
          models[0][0] == models[1][0] and len(models[0][1]) == len(models[1][1]) == 19 and
          all(array.tobytes() == models[1][1][name].tobytes() for name, array in models[0][1].items()),
          "Installed reference and restored state differ from archived 19-tensor checkpoint")
    png = rendered / "preview.png"
    with Image.open(png) as image:
        check(image.mode == "RGB" and image.size == (32, 16), "Installed preview layout differs")
        decoded = sha256(image.tobytes()).hexdigest()
    render = read(rendered / "receipt.json")
    check(digest(png) == proof["preview_png"] and png.read_bytes() == archives["preview_png"].read_bytes() and
          decoded == proof["preview_rgb"] and render["frame_sha256"] == proof["preview_frame"] and
          render["descriptor_sha256"] == digest(resumed / "preview.json") == digest(direct / "preview.json") and
          render["checkpoint_sha256"] == proof["endpoint"], "Installed PNG or resumed descriptor differs")

    exported_result = post["cpu_export"]
    folder = artifact / "installed-ply"
    ply = folder / "model.ply"
    ply_receipt = read(folder / "receipt.json")
    verify_origin(exported_result["origin"], package["source_inventory"], native.cpu.EXPORT,
                  ("export_checkpoint_ply.py", "preview_checkpoint.py", "training/practical_checkpoint.py"))
    header, params = models[1]
    extent = verify_ply(ply, header["population"], params)
    check(exported_result["receipt"] == ply_receipt and ply_receipt["ply_sha256"] == digest(ply) == PLY_SHA and
          ply_receipt["descriptor_sha256"] == render["descriptor_sha256"] and ply_receipt["checkpoint_sha256"] ==
          render["checkpoint_sha256"] and ply_receipt["step"] == header["steps"] == 2 and
          exported_result["verified_payload_bytes"] == extent == 8704, "Installed PLY binding or exact payload differs")
    return dict(phase=359, status="VERIFIED", source_tree=package["source_tree"], github_commit=package["github_commit"],
                wheel_sha256=digest(wheel), report_sha256=digest(report), export_report_sha256=digest(exported),
                cpu_receipt_sha256=native.CPU, installed_cpu_tests=66, native_processes=4,
                peak_admitted_pct=raw["peak_admitted_pct"], members=27, rows=rows,
                corrected_descriptor_sha256=digest(actual_input), checkpoint_sha256=proof["endpoint"],
                exact_endpoint_tensors=19, png_sha256=digest(png), decoded_sha256=decoded,
                ply_sha256=digest(ply), verified_ply_parameter_fields=5, verified_ply_payload_bytes=extent,
                export_loaded_project_modules=len(exported_result["origin"]["project_files"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("report", "exported", "wheel", "cpu-private", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    write_report(args.out, audit(args.report, args.exported, args.wheel, args.cpu_private))
