"""Qualify fresh-process prepared training at 336x252 across its second real edit."""

from hashlib import sha256
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from time import sleep
from unittest.mock import patch

import numpy as np

import phase191_training_lease as training_lease
import run_phase181_matched_capacity as admission
from phase138_checkpoint import hash_inventory
from phase140_gpu_lease import require_inherited_lease
from phase147_evidence import indexed
from qualification_common import ROOT, digest, invariants, inventory, metadata, write_report
from run_phase140_143 import label
from run_phase164_dense import parser
from run_phase231_foundation import campaign
from run_phase261_integrated import SOURCES
from run_phase297_replay import check
from run_phase334_kitchen_final import DOC, GPU_CEILING, shared_admission
from run_phase336_prepared_training import PREVIEW_CAMERA, SEED, origin, train_args
from run_phase337_prepared_process_restart import MODES, child, parent, prior, read

STAGE = "338"
SIZE = [336, 252]
FIRST_EDIT, BEFORE_EDIT, SECOND_EDIT, END = 120, 239, 240, 241
CONTRACT = "phase291_320/PHASE338_PREPARED_RESOLUTION_CAPACITY_CONTRACT.md"
P337 = DOC / "phase337_prepared_process_restart_readback.json"
P337_SHA = "0c655ea4820ceae7e6b8ed13efb18efd1a17841bef436e522b74df35d87773e7"


def prepared():
    base = Path(os.environ["KITCHEN_PHASE338_PREPARED"]).resolve(strict=True)
    receipt_path = base / "receipt.json"
    fixture_sha = os.environ["KITCHEN_PHASE338_PREPARED_SHA256"]
    check(digest(receipt_path) == fixture_sha and digest(P337) == P337_SHA, "Capacity fixture or restart evidence differs")
    receipt, restart = read(receipt_path), read(P337)
    descriptor, bundle = base / "descriptor.json", base / "prepared.npz"
    spec = read(descriptor)
    _, order, _, lineage = origin()
    check(receipt["phase"] == int(STAGE) and receipt["status"] == "PASS" and receipt["seed"] == SEED and
          receipt["size"] == spec["size"] == SIZE and
          receipt["parent_fixture_receipt_sha256"] == parent()["fixture_receipt_sha256"] and
          bundle.stat().st_size == receipt["prepared_bytes"] <= 64 * 2**20 and
          receipt["train_reads"] == 255 and receipt["dev_reads"] == receipt["final_reads"] == 0 and
          all(receipt[k] == v for k, v in lineage.items()) and
          spec["seed"] == SEED and spec["sampler_order"] == order and
          spec["views"] == [dict(id=f"train-{i:04d}", role="train") for i in range(255)] and
          digest(descriptor) == receipt["descriptor_sha256"] and
          digest(bundle) == receipt["prepared_sha256"] == spec["prepared_sha256"] and
          spec["protocol_sha256"] == receipt["protocol_sha256"] and
          restart["status"] == "VERIFIED" and restart["exact_checkpoint"] and restart["exact_float32_rgb"],
          "Unexpected capacity fixture or prior restart")
    return descriptor, bundle, receipt


def jobs(stage):
    check(stage == STAGE, "Unexpected capacity stage")
    _, _, receipt = prepared()
    return [dict(stage=stage, kind="real", workload="prepared-capacity", density="4096x336x252", block=block,
                 mode=mode, seed=SEED, gpu_ceiling=GPU_CEILING,
                 descriptor_sha256=receipt["descriptor_sha256"], prepared_sha256=receipt["prepared_sha256"],
                 fixture_receipt_sha256=os.environ["KITCHEN_PHASE338_PREPARED_SHA256"], size=SIZE,
                 before_edit=BEFORE_EDIT, edit=SECOND_EDIT, endpoint=END) for block, mode in enumerate(MODES)]


def check_events(events, expected_steps):
    check([event["step"] for event in events] == expected_steps, "Unexpected population edit trajectory")
    for event in events:
        counts = [event[key] for key in ("cloned", "split", "pruned")]
        check(all(type(count) is int and count >= 0 for count in counts) and sum(counts) > 0 and
              128 <= event["before"] <= 6144 and 128 <= event["after"] <= 6144 and
              event["after"] == event["before"] + counts[0] + counts[1] - counts[2] and
              event["next_id"] >= event["after"], "Invalid population edit evidence")


def train_cell(directory, job, fd):
    from mlx_gs.training import practical_checkpoint as codec

    descriptor, bundle, fixture = prepared()
    name = label(job)
    out = directory / f"{name}.private"
    mode = job["mode"]
    start, end = {"reference": (0, END), "before-edit": (0, BEFORE_EDIT), "resumed": (BEFORE_EDIT, END)}[mode]
    argv = [*train_args(descriptor, bundle, fixture), "--out", str(out), "--steps", str(end-start),
            "--preview-camera", PREVIEW_CAMERA]
    resume_sha = None
    original_path = None
    original = None
    previous = None
    if mode != "reference":
        original_path, original = prior(directory, jobs(STAGE)[0])
    if mode == "resumed":
        earlier_path, previous = prior(directory, jobs(STAGE)[1])
        resume_sha = previous["checkpoint_sha256"]
        argv.extend(["--resume", str(earlier_path / "model.splat"), "--resume-sha256", resume_sha])
    run = child(directory, name, fd, "mlx_gs.prepared_train", argv)
    receipt_path = out / "receipt.json"
    receipt = read(receipt_path)
    model = out / "model.splat"
    frame = out / "preview.json"
    model_sha = digest(model)
    header, arrays = codec.load(model, job["descriptor_sha256"])
    order = read(descriptor)["sampler_order"]
    expected_events = [s for s in (FIRST_EDIT, SECOND_EDIT) if start < s <= end]
    check(receipt == read(directory / f"{name}.stdout.json") and receipt["status"] == "PASS" and
          receipt["identity"] == job["descriptor_sha256"] and receipt["prepared_sha256"] == job["prepared_sha256"] and
          receipt["start_step"] == start and receipt["step"] == header["steps"] == end and
          receipt.get("resume_sha256") == resume_sha and header["runtime"]["sampler_order"] == order and
          header["runtime"]["seed"] == SEED and receipt["training_views"] == 255 and
          receipt["view_indices"] == order[start:end] and len(arrays) == 19 and
          receipt["edits"] == header["runtime"]["edits"] == end // FIRST_EDIT and
          receipt["population"] == header["population"] and receipt["checkpoint_sha256"] == model_sha and
          receipt["preview_descriptor_sha256"] == digest(frame) and
          receipt["preview_camera_id"] == PREVIEW_CAMERA and
          read(frame)["camera"]["size"] == SIZE and math.isfinite(receipt["last_loss"]) and
          0 <= receipt["preview_interactions"] <= 2_000_000,
          "Capacity trainer receipt, sampler or checkpoint differs")
    events = receipt["events"]
    check_events(events, expected_events)
    check((start != 0 or events[0]["before"] == 4096) and
          all(a["after"] == b["before"] for a, b in zip(events, events[1:])),
          "Population does not join across scheduled edits")
    check(events[-1]["next_id"] == header["runtime"]["next_id"] and events[-1]["after"] == header["population"],
          "Edit population differs from saved runtime")
    if mode == "before-edit":
        check(events == original["events"][:1], "Step-120 transaction differs from uninterrupted training")
    if mode == "resumed":
        ref_header, ref_arrays = codec.load(original_path / "model.splat", job["descriptor_sha256"])
        check(previous["events"] + events == original["events"] and previous["population"] == events[0]["before"] and
              header == ref_header and arrays.keys() == ref_arrays.keys() and
              all(np.array_equal(arrays[key], ref_arrays[key]) for key in arrays) and model_sha == original["checkpoint_sha256"] and
              receipt["preview_frame_sha256"] == original["preview_frame_sha256"] and
              receipt["preview_descriptor_sha256"] == original["preview_descriptor_sha256"] and
              receipt["last_loss"] == original["last_loss"], "Resumed capacity path differs from uninterrupted training")
    return dict(**run, checkpoint_sha256=model_sha, receipt_sha256=digest(receipt_path),
                preview_descriptor_sha256=receipt["preview_descriptor_sha256"],
                preview_frame_sha256=receipt["preview_frame_sha256"], preview_interactions=receipt["preview_interactions"],
                start_step=start, end_step=end, training_seconds=receipt["training_seconds"], last_loss=receipt["last_loss"],
                population=receipt["population"], tensor_count=len(arrays), events=events)


def preview_cell(directory, job, fd):
    from PIL import Image

    _, original = prior(directory, jobs(STAGE)[0])
    resumed_path, resumed = prior(directory, jobs(STAGE)[2])
    name = label(job)
    output = directory / f"{name}.private"
    check(original["checkpoint_sha256"] == resumed["checkpoint_sha256"] and
          original["preview_descriptor_sha256"] == resumed["preview_descriptor_sha256"],
          "Continuous and restored preview inputs differ")
    argv = ["--descriptor", str(resumed_path / "preview.json"), "--descriptor-sha256",
            resumed["preview_descriptor_sha256"], "--checkpoint", str(resumed_path / "model.splat"),
            "--out", str(output)]
    run = child(directory, name, fd, "mlx_gs.preview_checkpoint", argv)
    receipt_path = output / "receipt.json"
    receipt = read(receipt_path)
    png = output / "preview.png"
    with Image.open(png) as image:
        check(image.mode == "RGB" and list(image.size) == SIZE, "Capacity preview raster differs")
        rgb = np.array(image)
    check(receipt == read(directory / f"{name}.stdout.json") and receipt["status"] == "PASS" and
          receipt["identity"] == job["descriptor_sha256"] and receipt["checkpoint_sha256"] == resumed["checkpoint_sha256"] and
          receipt["descriptor_sha256"] == resumed["preview_descriptor_sha256"] and receipt["size"] == SIZE and
          receipt["step"] == END and receipt["camera_id"] == PREVIEW_CAMERA and receipt["role"] == "train" and
          receipt["frame_sha256"] == resumed["preview_frame_sha256"] == original["preview_frame_sha256"] and
          receipt["render"]["interactions"] == resumed["preview_interactions"] and receipt["png_sha256"] == digest(png),
          "Public capacity preview does not reproduce both training endpoints")
    descriptor, bundle, _ = prepared()
    views = [entry["id"] for entry in read(descriptor)["views"]]
    with np.load(bundle, allow_pickle=False) as payload:
        target = payload["targets"][views.index(PREVIEW_CAMERA)]
    error = (rgb.astype(np.float64) - target) / 255.0
    diagnostics = dict(camera=PREVIEW_CAMERA, role="train", encoding="decoded uint8 RGB",
                       psnr_db=-10 * math.log10(max(float(np.mean(np.square(error))), 1e-10)),
                       mean_abs_error=float(np.mean(np.abs(error))))
    return dict(**run, receipt_sha256=digest(receipt_path), checkpoint_sha256=receipt["checkpoint_sha256"],
                preview_frame_sha256=receipt["frame_sha256"], png_sha256=digest(png),
                decoded_rgb_sha256=sha256(rgb.tobytes()).hexdigest(), dimensions=SIZE, diagnostics=diagnostics,
                preview_resources=receipt["render"])


def worker(args):
    fd = require_inherited_lease()
    job = json.loads(args.worker)
    check(job in jobs(STAGE), "Unexpected capacity worker")
    wheels = read(args.out.parent / "wheel_cache_manifest.json")
    check(wheels == read(DOC / "wheels.json") and not wheels["missing"], "Isolated wheels differ")
    try:
        result = (preview_cell(args.out.parent, job, fd) if job["mode"] == "preview"
                  else train_cell(args.out.parent, job, fd))
    finally:
        sleep(4)
    checks = {k: result[k] for k in ("receipt_sha256", "stdout_sha256", "stderr_sha256")}
    write_report(args.out, dict(status="PASS", job=job, invariants=invariants(), runtime=metadata(),
                               dependency_inventory_sha=hash_inventory(inventory()), result=result,
                               output_checksums=checks))
    return 0


def summarize(rows, stage):
    result = list(indexed(rows, jobs(stage)).values())
    check([row["job"]["mode"] for row in result] == list(MODES), "Capacity process order differs")
    processes = {row["job"]["mode"]: row["result"] for row in result}
    cli_post = {row["cli_pid"] for row in processes.values()}
    wrappers = {row["worker_pid"] for row in processes.values()}
    check(len(cli_post) == len(wrappers) == 4 and not cli_post & wrappers and
          all(row["lease_inherited"] and row["returncode"] == 0 for row in processes.values()),
          "Capacity matrix does not establish four new CLI processes")
    reference, before, resumed, preview = (processes[mode] for mode in MODES)
    check(reference["checkpoint_sha256"] == resumed["checkpoint_sha256"] == preview["checkpoint_sha256"] and
          reference["events"] == before["events"] + resumed["events"] and
          reference["preview_frame_sha256"] == resumed["preview_frame_sha256"] == preview["preview_frame_sha256"],
          "Capacity checkpoint, edits or public frame differs")
    return dict(
        exact_checkpoint=True, exact_population_edits=True, exact_float32_rgb=True, public_png_verified=True,
        dimensions=SIZE, cli_processes=4, compared_tensors=resumed["tensor_count"], executed_updates=[END, BEFORE_EDIT, END-BEFORE_EDIT],
        unique_train_views=END, dev_reads=0, final_reads=0, events=reference["events"],
        last_training_loss=reference["last_loss"], public_preview_diagnostics=preview["diagnostics"],
        public_preview_resources=preview["preview_resources"],
        max_process_rss_bytes=max(row["rss_bytes"] for row in processes.values()), rows=processes,
    )


def main():
    sys.path.insert(0, str(ROOT))
    cli = parser()
    cli.add_argument("--cpu-preflight", action="store_true")
    args = cli.parse_args()
    if args.worker:
        return worker(args)
    if args.cpu_preflight:
        fixture = prepared()
        argv = [sys.executable, "-E", "-m", "mlx_gs.prepared_train", *train_args(*fixture), "--validate-only"]
        result = subprocess.run(argv, cwd=ROOT, capture_output=True, text=True, check=True, timeout=60)
        receipt = json.loads(result.stdout)
        check(receipt["status"] == "PASS" and receipt["identity"] == fixture[2]["descriptor_sha256"],
              "Public capacity validation differs")
        write_report(args.out, dict(status="PASS", jobs=jobs(STAGE), validation=receipt))
        return 0
    check(args.resume_from is None and args.stop_after is None, "Capacity test requires four fresh workers")
    with (patch.object(admission, "CEILING", GPU_CEILING),
          patch.object(training_lease, "stable_gate", shared_admission)):
        return campaign(args, STAGE, Path(__file__).name, jobs, summarize, (
            *SOURCES, CONTRACT, "freeze_phase334_kitchen_scoring.py", "prepare_phase338_kitchen_capacity.py",
            "run_phase181_matched_capacity.py", "run_phase297_replay.py", "run_phase331_kitchen_three_arm.py",
            "run_phase334_kitchen_final.py", "run_phase336_prepared_training.py", "run_phase337_prepared_process_restart.py",
            "phase291_320/phase331_kitchen_three_arm_readback.json", "phase291_320/phase337_prepared_process_restart_readback.json",
            "phase291_320/phase336_prepared_training_readback.json", "phase291_320/wheels.json",
            "../../../../mlx_gs/prepared_train.py", "../../../../mlx_gs/preview_checkpoint.py",
            "../../../../mlx_gs/training/deterministic_shape.py",
        ))


if __name__ == "__main__":
    sys.exit(main())
