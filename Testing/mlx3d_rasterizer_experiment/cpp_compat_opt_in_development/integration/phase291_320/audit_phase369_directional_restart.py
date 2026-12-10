"""Independently reopen the Phase 369 native activation, recovery and preview."""
import argparse
from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from PIL import Image

from audit_phase345_347_process_outputs import (
    HERE, check, covered_source, digest, gate, load_training, read, same_arrays,
)
from mlx_gs.training.directional_identity import BACKEND, checkpoint_identity

SOURCE_TREE = "3feecc01a2275ab5be74a4a82f852ca50a20cc06"
GITHUB_COMMIT = "5c0846d380dbc3d84924bcd076ca4bbbe196bbee"
REPORT_SHA = "728a046c328921d4ebcc1eab718d43cc094ee74fe1127700f7aafcd836c612e8"
MODES = ("active-proof", "reference", "before-edit", "resumed", "preview")
INTERVALS = {"active-proof": (0, 1), "reference": (0, 121), "before-edit": (0, 119), "resumed": (119, 121)}
VIEWS = [{"id": "train-0049", "role": "train"}, {"id": "train-0000", "role": "train"}]


def tensor_digest(array):
    return sha256(array.tobytes()).hexdigest()


def authenticate_campaign(path, source_hash):
    folder = path.with_name(path.stem + "_artifacts")
    report = read(path)
    manifest, locks = report["manifest"], report["lock_events"]
    check(digest(path) == REPORT_SHA and report["phase"] == manifest["phase"] == "369"
          and report["status"] == "PASS" and report["executed_verified"] == len(report["workers"]) == 5
          and report["reused"] == 0 and read(folder / "manifest.json") == manifest
          and read(folder / "wheel_cache_manifest.json") == read(HERE / "wheels.json")
          and [entry["event"] for entry in locks] == ["acquired", "owner_closed"]
          and locks[0]["pid"] == locks[-1]["pid"], "Frozen campaign or lease differs")
    covered_source(manifest, SOURCE_TREE)
    identity = checkpoint_identity(source_hash)
    previous = datetime.fromisoformat(locks[0]["utc"])
    admitted, pids, rows = [], set(), {}
    for mode, entry, job in zip(MODES, report["workers"], manifest["jobs"], strict=True):
        base = folder / entry["name"]
        output = base.with_suffix(".private")
        receipt_path = output / "receipt.json"
        worker_path = base.with_suffix(".json")
        receipt, marker, worker = read(receipt_path), read(base.with_suffix(".checkpoint.json")), read(worker_path)
        result = worker["result"]
        check(mode == job["mode"] and source_hash == job["descriptor_sha256"] and marker["manifest"] == manifest
              and worker == entry["result"] and marker == entry["checkpoint"] and job == worker["job"] == marker["job"]
              and marker["report_sha"] == digest(worker_path) and marker["log_sha"] == digest(base.with_suffix(".log"))
              and report["runtime_dependency_sha256"] == worker["dependency_inventory_sha"]
              and receipt["status"] == worker["status"] == "PASS" and receipt["identity"] == identity
              and marker["returncode"] == result["returncode"] == 0 and result["lease_inherited"]
              and digest(receipt_path) == result["receipt_sha256"] == worker["output_checksums"]["receipt_sha256"],
              f"Worker or marker differs for {mode}")
        admitted.extend(gate(marker))
        begin = datetime.fromisoformat(marker["gate"]["confirmations"][0]["utc"])
        complete = datetime.fromisoformat(marker["completed_utc"])
        check(previous < begin < complete and result["wall_seconds"] > 0, f"Unverified ordering for {mode}")
        previous = complete
        ids = {result["worker_pid"]}
        if mode == "active-proof":
            check(result == report["matrix"]["active_update"], "Activation report differs")
            metadata = base.with_suffix(".active-proof.json")
            check(read(metadata) == result["active_evidence"] and
                  digest(metadata) == result["active_evidence_sha256"] == worker["output_checksums"]["active_evidence_sha256"],
                  "Activation sidecar differs")
        else:
            ids.add(result["cli_pid"])
            module = "mlx_gs.preview_checkpoint" if mode == "preview" else "mlx_gs.prepared_train_streamed"
            stdout, stderr = base.with_suffix(".stdout.json"), base.with_suffix(".stderr.log")
            check(len(ids) == 2 and result["module"] == module and read(stdout) == receipt
                  and digest(stdout) == result["stdout_sha256"] == worker["output_checksums"]["stdout_sha256"]
                  and digest(stderr) == result["stderr_sha256"] == worker["output_checksums"]["stderr_sha256"]
                  and result == report["matrix"]["rows"][MODES.index(mode) - 1] and result["rss_bytes"] > 0,
                  f"Literal CLI evidence differs for {mode}")
        check(not pids.intersection(ids), f"Process ID repeated for {mode}")
        pids.update(ids)
        rows[mode] = (output, receipt, result)
    check(max(admitted) == report["peak_admitted_pct"] and len(pids) == 9
          and previous < datetime.fromisoformat(locks[-1]["utc"])
          and all(report["matrix"][field] == 0 for field in ("source_image_reads", "dev_reads", "final_reads")),
          "Process isolation, device admission, or data access differs")
    return rows, admitted, len(manifest["scripts"])


def verify_activation(evidence, arrays):
    check(evidence["selected_rows"] == [713] and evidence["candidate_rejected_by_v3"]
          and evidence["selected_interactions"] == 1 and evidence["directional_tile_visits"] == 310
          and evidence["ordinary_camera_id"] == "train-0000"
          and evidence["ordinary_native_selected_rows"] == evidence["ordinary_directional_worklist_calls"] == 0
          and evidence["ordinary_gradients_forward_and_loss_exact"] and evidence["unselected_means_exact"]
          and evidence["other_gradients_exact"] and evidence["forward_and_loss_exact"]
          and evidence["selected_gradient_changed_vs_v3"], "Selected or ordinary directional evidence differs")
    mask = np.zeros(4096, dtype=np.bool_)
    mask[713] = True
    gradient = np.asarray(evidence["selected_mean_gradient"], dtype=np.float32)
    before = np.asarray(evidence["chosen_parameters_before"], dtype=np.float32)
    after = np.asarray(evidence["chosen_parameters_after"], dtype=np.float32)
    check(gradient.shape == (3,) and np.isfinite(gradient).all() and np.any(gradient)
          and tensor_digest(mask) == evidence["native_mask_sha256"]
          and tensor_digest(gradient) == evidence["direct_row_sha256"]
          and before.tobytes() != after.tobytes() and after.tobytes() == arrays["parameter_means"][713].tobytes()
          and tensor_digest(after) == evidence["applied_selected_row_bits_sha256"]
          and tensor_digest(arrays["m_means"][713]) == evidence["selected_mean_moment_sha256"],
          "Directional mask, selected gradient, or stored Adam update differs")


def verify_preview(row, resumed, spec):
    output, receipt, result = row
    png = output / "preview.png"
    with Image.open(png, formats=("PNG",)) as image:
        check(image.mode == "RGB" and list(image.size) == spec["size"], "Unexpected preview layout")
        decoded = sha256(image.tobytes()).hexdigest()
    check(receipt["png_sha256"] == result["png_sha256"] == digest(png)
          and result["decoded_rgb_sha256"] == decoded and receipt["frame_sha256"] == resumed["preview_frame_sha256"]
          and receipt["checkpoint_sha256"] == resumed["checkpoint_sha256"]
          and receipt["descriptor_sha256"] == resumed["preview_descriptor_sha256"]
          and receipt["role"] == "train" and receipt["camera_id"] == VIEWS[0]["id"], "Corrected preview differs")
    return receipt["png_sha256"], decoded


def audit(path, descriptor):
    source_hash = digest(descriptor)
    spec = read(descriptor)
    fixture = read(HERE / "phase369_directional_fixture_readback.json")
    check(source_hash == fixture["descriptor_sha256"] and spec["size"] == [640, 480]
          and spec["backend"] == BACKEND and spec["version"] == 4 and spec["views"] == VIEWS
          and spec["sampler_order"] == [0, 1], "Frozen two-view descriptor differs")
    rows, levels, source_count = authenticate_campaign(path, source_hash)
    identity = checkpoint_identity(source_hash)
    checkpoints = {}
    for mode, (start, end) in INTERVALS.items():
        output, receipt, result = rows[mode]
        model, header, arrays = load_training(output, receipt, identity)
        checkpoints[mode] = model, header, arrays, receipt
        events = receipt["events"]
        check(receipt["start_step"] == start and receipt["step"] == header["steps"] == end
              and receipt["view_indices"] == [i % 2 for i in range(start, end)]
              and header["runtime"]["sampler_order"] == [0, 1] and header["runtime"]["edits"] == len(events)
              and [event["step"] for event in events] == ([120] if end == 121 else [])
              and all(event["cloned"] + event["pruned"] + event["split"] > 0 and
                      event["after"] == event["before"] + event["cloned"] + event["split"] - event["pruned"]
                      for event in events), f"Checkpoint interval, view exposure or population edit differs for {mode}")
        if mode == "active-proof":
            verify_activation(result["active_evidence"], arrays)
    ref_model, ref_header, ref_arrays, reference = checkpoints["reference"]
    _, _, _, prefix = checkpoints["before-edit"]
    model, header, arrays, resumed = checkpoints["resumed"]
    check(reference["view_indices"] == prefix["view_indices"] + resumed["view_indices"]
          and reference["events"] == resumed["events"] and resumed["resume_sha256"] == prefix["checkpoint_sha256"]
          and ref_model.read_bytes() == model.read_bytes() and ref_header == header and same_arrays(ref_arrays, arrays)
          and all(reference[field] == resumed[field] for field in
                  ("checkpoint_sha256", "preview_frame_sha256", "preview_descriptor_sha256", "last_loss")),
          "Uninterrupted and resumed outputs differ")
    png, decoded = verify_preview(rows["preview"], resumed, spec)
    evidence = rows["active-proof"][2]["active_evidence"]
    return dict(phase=369, status="VERIFIED", supervisor_report_sha256=digest(path),
                source_github_commit=GITHUB_COMMIT, source_git_tree=SOURCE_TREE, verified_source_files=source_count, fresh_literal_cli_processes=4,
                all_admission_readings_pct=levels, peak_admitted_gpu_pct=max(levels),
                exact_endpoint=True, endpoint_tensor_count=len(arrays), checkpoint_sha256=digest(model),
                preview_png_sha256=png, preview_decoded_rgb_sha256=decoded, events=resumed["events"],
                activation=evidence, source_image_reads=0, dev_reads=0, final_reads=0)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("report", type=Path)
    cli.add_argument("descriptor", type=Path)
    arguments = cli.parse_args()
    print(json.dumps(audit(arguments.report, arguments.descriptor), sort_keys=True, separators=(",", ":")))
