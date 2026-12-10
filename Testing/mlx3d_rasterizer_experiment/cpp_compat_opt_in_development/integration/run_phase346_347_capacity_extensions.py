"""Qualify a larger streamed raster and a larger nested start through fresh CLI restarts."""

from contextlib import contextmanager
from dataclasses import dataclass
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
from run_phase336_prepared_training import EDIT, PREVIEW_CAMERA, SEED, origin, train_args
from run_phase337_prepared_process_restart import MODES, child, prior, read
from run_phase338_prepared_resolution_capacity import check_events

CONTRACT = "phase291_320/PHASE346_347_CAPACITY_EXTENSIONS_CONTRACT.md"
SWEEP = DOC / "kitchen_initial_capacity_sweep_readback.json"
SWEEP_SHA = "b300919395bcd1a01a61d665a98a467bd39de522514d1def952431cbea070445"
PINS = {
    "mlx_gs/prepared_train.py": "171756f5204ef5052d0bafb41871466cec0da6398934d33ea9bd369d05dda4f0",
    "mlx_gs/prepared_train_streamed.py": "69e6a858225c479ede10d446563be33fab38e199668bbf3c107334ac2684983f",
    "mlx_gs/preview_checkpoint.py": "42fe4b88b96836a494efe0c87abceb17ff52316bf9f17e8f4d1484c4f14697f1",
    "mlx_gs/training/bounded_tiles.py": "591df36095b630837500d5e282ee1aca5caf1f83032e34f26a03167d808db459",
    "mlx_gs/training/deterministic_shape.py": "0ceb8f9c25150b72c201eaa57bddc5960389433509c4f47c256bec7d6b9cbbba",
    "mlx_gs/training/practical_checkpoint.py": "d9c004fafbfb6eec6adc06b41e6c732d79946e035fce209531dae5d53c3d012d",
}


@dataclass(frozen=True)
class Case:
    stage: str
    size: tuple[int, int]
    initial_population: int
    endpoint: int
    streamed: bool

    @property
    def module(self):
        return "mlx_gs.prepared_train_streamed" if self.streamed else "mlx_gs.prepared_train"

    @property
    def prefix(self):
        return self.endpoint - 2


CASES = {
    "346": Case("346", (704, 528), 4096, 241, True),
    "347": Case("347", (336, 252), 6144, 121, False),
}


def prepared(case):
    check(all(digest(ROOT / path) == sha for path, sha in PINS.items()) and digest(SWEEP) == SWEEP_SHA,
          "Capacity runtime or CPU sweep differs from its frozen sources")
    base = Path(os.environ[f"KITCHEN_PHASE{case.stage}_PREPARED"]).resolve(strict=True)
    receipt_path = base / "receipt.json"
    receipt_sha = digest(receipt_path)
    check(receipt_sha == os.environ[f"KITCHEN_PHASE{case.stage}_PREPARED_SHA256"], "Capacity fixture receipt differs")
    receipt = read(receipt_path)
    descriptor = base / "descriptor.json"
    spec = read(descriptor)
    storage = base / ("prepared" if case.streamed else "prepared.npz")
    storage_hash = digest(storage / "manifest.json" if case.streamed else storage)
    _, order, _, lineage = origin()
    gate = receipt["initial_projection"]
    check(receipt["phase"] == int(case.stage) and receipt["status"] == "PASS" and receipt["seed"] == spec["seed"] == SEED and
          receipt["size"] == spec["size"] == list(case.size) and receipt["training_views"] == 255 and
          receipt["initial_population"] == case.initial_population and receipt["cpu_sweep_sha256"] == SWEEP_SHA and
          receipt["dev_reads"] == receipt["final_reads"] == 0 and all(receipt[k] == v for k, v in lineage.items()) and
          digest(descriptor) == receipt["descriptor_sha256"] and
          storage_hash == receipt["prepared_sha256"] == spec["prepared_sha256"] and
          spec["version"] == (2 if case.streamed else 1) and spec["protocol_sha256"] == receipt["protocol_sha256"] and
          spec["sampler_order"] == order and spec["views"] == [dict(id=f"train-{i:04d}", role="train") for i in range(255)] and
          gate["target_gate"] is True and gate["depth_spill_views"] == 0 and gate["max_padded_interactions"] < 2_000_000,
          "Capacity fixture lineage, geometry, prepared bytes or initial numeric bound differs")
    return descriptor, storage, receipt


def jobs(stage):
    case = CASES[stage]
    _, _, receipt = prepared(case)
    width, height = case.size
    return [dict(stage=stage, kind="real", workload="kitchen-capacity", density=f"{case.initial_population}x{width}x{height}",
                 block=block, mode=mode, seed=SEED, gpu_ceiling=GPU_CEILING, size=list(case.size),
                 initial_population=case.initial_population, descriptor_sha256=receipt["descriptor_sha256"],
                 prepared_sha256=receipt["prepared_sha256"],
                 fixture_receipt_sha256=os.environ[f"KITCHEN_PHASE{stage}_PREPARED_SHA256"],
                 before_edit=case.prefix, endpoint=case.endpoint) for block, mode in enumerate(MODES)]


def train_cell(case, directory, job, fd):
    from mlx_gs.training import practical_checkpoint as codec

    descriptor, storage, fixture = prepared(case)
    name = label(job)
    out = directory / f"{name}.private"
    mode = job["mode"]
    start, end = {"reference": (0, case.endpoint), "before-edit": (0, case.prefix),
                  "resumed": (case.prefix, case.endpoint)}[mode]
    argv = [*train_args(descriptor, storage, fixture), "--out", str(out), "--steps", str(end-start),
            "--preview-camera", PREVIEW_CAMERA]
    resume_sha = None
    if mode != "reference":
        reference_path, reference = prior(directory, jobs(case.stage)[0])
    if mode == "resumed":
        prefix_path, prefix = prior(directory, jobs(case.stage)[1])
        resume_sha = prefix["checkpoint_sha256"]
        argv.extend(["--resume", str(prefix_path / "model.splat"), "--resume-sha256", resume_sha])
    run = child(directory, name, fd, case.module, argv)
    receipt_path, model, frame = (out / kind for kind in ("receipt.json", "model.splat", "preview.json"))
    receipt = read(receipt_path)
    model_sha = digest(model)
    header, arrays = codec.load(model, job["descriptor_sha256"])
    order = read(descriptor)["sampler_order"]
    check(receipt == read(directory / f"{name}.stdout.json") and receipt["status"] == "PASS" and
          receipt["identity"] == job["descriptor_sha256"] and receipt["prepared_sha256"] == job["prepared_sha256"] and
          receipt["version"] == (2 if case.streamed else 1) and
          (not case.streamed or receipt["target_validation"] == "consumed_views") and
          receipt["start_step"] == start and receipt["step"] == header["steps"] == end and
          receipt.get("resume_sha256") == resume_sha and header["runtime"]["sampler_order"] == order and
          header["runtime"]["seed"] == SEED and receipt["training_views"] == 255 and
          receipt["view_indices"] == [order[i % len(order)] for i in range(start, end)] and len(arrays) == 19 and
          receipt["edits"] == header["runtime"]["edits"] == end // EDIT and
          receipt["population"] == header["population"] and receipt["checkpoint_sha256"] == model_sha and
          receipt["preview_descriptor_sha256"] == digest(frame) and receipt["preview_camera_id"] == PREVIEW_CAMERA and
          read(frame)["camera"]["size"] == list(case.size) and math.isfinite(receipt["last_loss"]) and
          math.isfinite(receipt["training_seconds"]) and 0 < receipt["training_seconds"] <= run["wall_seconds"] and
          0 <= receipt["preview_interactions"] <= 2_000_000, "Capacity trainer receipt, sampler or checkpoint differs")
    events = receipt["events"]
    check_events(events, [step for step in range(EDIT, end + 1, EDIT) if step > start])
    base_population = prefix["population"] if mode == "resumed" else case.initial_population
    if events:
        check(events[0]["before"] == base_population and all(a["after"] == b["before"] for a, b in zip(events, events[1:])) and
              events[-1]["after"] == header["population"] and events[-1]["next_id"] == header["runtime"]["next_id"],
              "Population does not join across the scheduled transaction")
    else:
        check(header["population"] == base_population, "Population differs before its first scheduled edit")
    if mode == "before-edit":
        check(events == reference["events"][:end // EDIT], "Prefix population edit differs from uninterrupted training")
    if mode == "resumed":
        ref_header, ref_arrays = codec.load(reference_path / "model.splat", job["descriptor_sha256"])
        check(prefix["events"] + events == reference["events"] and header == ref_header and
              arrays.keys() == ref_arrays.keys() and all(np.array_equal(arrays[k], ref_arrays[k]) for k in arrays) and
              model_sha == reference["checkpoint_sha256"] and receipt["last_loss"] == reference["last_loss"] and
              receipt["preview_frame_sha256"] == reference["preview_frame_sha256"] and
              receipt["preview_descriptor_sha256"] == reference["preview_descriptor_sha256"],
              "Fresh resumed capacity run differs from the uninterrupted endpoint")
    return dict(**run, checkpoint_sha256=model_sha, receipt_sha256=digest(receipt_path),
                preview_descriptor_sha256=receipt["preview_descriptor_sha256"],
                preview_frame_sha256=receipt["preview_frame_sha256"], preview_interactions=receipt["preview_interactions"],
                start_step=start, end_step=end, training_seconds=receipt["training_seconds"], last_loss=receipt["last_loss"],
                population=receipt["population"], tensor_count=len(arrays), events=events)


@contextmanager
def preview_target(case, descriptor, storage, fixture):
    if case.streamed:
        from mlx_gs.prepared_train_streamed import open_prepared

        with open_prepared(descriptor, fixture["descriptor_sha256"], storage) as (spec, arrays):
            index = [entry["id"] for entry in spec["views"]].index(PREVIEW_CAMERA)
            yield arrays["targets"][index]
    else:
        from mlx_gs.prepared_train import load_prepared

        spec, arrays = load_prepared(descriptor, fixture["descriptor_sha256"], storage)
        index = [entry["id"] for entry in spec["views"]].index(PREVIEW_CAMERA)
        yield arrays["targets"][index]


def preview_cell(case, directory, job, fd):
    from PIL import Image

    _, reference = prior(directory, jobs(case.stage)[0])
    resumed_path, resumed = prior(directory, jobs(case.stage)[2])
    name = label(job)
    output = directory / f"{name}.private"
    check(reference["checkpoint_sha256"] == resumed["checkpoint_sha256"] and
          reference["preview_descriptor_sha256"] == resumed["preview_descriptor_sha256"],
          "Continuous and restored capacity preview inputs differ")
    argv = ["--descriptor", str(resumed_path / "preview.json"), "--descriptor-sha256",
            resumed["preview_descriptor_sha256"], "--checkpoint", str(resumed_path / "model.splat"), "--out", str(output)]
    run = child(directory, name, fd, "mlx_gs.preview_checkpoint", argv)
    receipt_path, png = output / "receipt.json", output / "preview.png"
    receipt = read(receipt_path)
    with Image.open(png) as image:
        check(image.mode == "RGB" and image.size == case.size, "Capacity preview raster differs")
        rgb = np.array(image)
    check(receipt == read(directory / f"{name}.stdout.json") and receipt["status"] == "PASS" and
          receipt["identity"] == job["descriptor_sha256"] and
          receipt["checkpoint_sha256"] == resumed["checkpoint_sha256"] and
          receipt["descriptor_sha256"] == resumed["preview_descriptor_sha256"] and receipt["size"] == list(case.size) and
          receipt["step"] == case.endpoint and receipt["camera_id"] == PREVIEW_CAMERA and receipt["role"] == "train" and
          receipt["frame_sha256"] == resumed["preview_frame_sha256"] == reference["preview_frame_sha256"] and
          receipt["render"]["interactions"] == resumed["preview_interactions"] and receipt["png_sha256"] == digest(png),
          "Capacity preview does not reproduce both training endpoints")
    with preview_target(case, *prepared(case)) as target:
        error = (rgb.astype(np.float64) - target) / 255.0
    diagnostics = dict(camera=PREVIEW_CAMERA, role="train", encoding="decoded uint8 RGB",
                       psnr_db=-10 * math.log10(max(float(np.mean(np.square(error))), 1e-10)),
                       mean_abs_error=float(np.mean(np.abs(error))))
    return dict(**run, receipt_sha256=digest(receipt_path), checkpoint_sha256=receipt["checkpoint_sha256"],
                preview_frame_sha256=receipt["frame_sha256"], png_sha256=digest(png),
                decoded_rgb_sha256=sha256(rgb.tobytes()).hexdigest(), dimensions=list(case.size), diagnostics=diagnostics,
                preview_resources=receipt["render"])


def worker(args):
    fd = require_inherited_lease()
    job = json.loads(args.worker)
    stage = job["stage"]
    case = CASES[stage]
    check(job in jobs(stage), "Unexpected capacity worker")
    wheels = read(args.out.parent / "wheel_cache_manifest.json")
    check(wheels == read(DOC / "wheels.json") and not wheels["missing"], "Isolated wheels differ")
    try:
        result = (preview_cell(case, args.out.parent, job, fd) if job["mode"] == "preview"
                  else train_cell(case, args.out.parent, job, fd))
    except (ValueError, RuntimeError, MemoryError, OSError, subprocess.TimeoutExpired) as exc:
        logs = [args.out.with_suffix(suffix) for suffix in (".stdout.json", ".stderr.log")]
        private = {log.name: dict(bytes=log.stat().st_size, sha256=digest(log)) for log in logs if log.is_file()}
        write_report(args.out.with_suffix(".failure.json"), dict(
            status="INCOMPLETE", mode=job["mode"], stage=stage, reason=str(exc), retained_private_logs=private))
        raise
    finally:
        sleep(4)
    checks = {k: result[k] for k in ("receipt_sha256", "stdout_sha256", "stderr_sha256")}
    write_report(args.out, dict(status="PASS", job=job, invariants=invariants(), runtime=metadata(),
                               dependency_inventory_sha=hash_inventory(inventory()), result=result,
                               output_checksums=checks))
    return 0


def summarize(rows, stage):
    result = list(indexed(rows, jobs(stage)).values())
    case = CASES[stage]
    check([row["job"]["mode"] for row in result] == list(MODES), "Capacity process order differs")
    processes = {row["job"]["mode"]: row["result"] for row in result}
    cli_pids = {row["cli_pid"] for row in processes.values()}
    wrappers = {row["worker_pid"] for row in processes.values()}
    reference, prefix, resumed, preview = (processes[mode] for mode in MODES)
    check(len(cli_pids) == len(wrappers) == 4 and not cli_pids & wrappers and
          all(row["lease_inherited"] and row["returncode"] == 0 for row in processes.values()) and
          reference["checkpoint_sha256"] == resumed["checkpoint_sha256"] == preview["checkpoint_sha256"] and
          reference["events"] == prefix["events"] + resumed["events"] and
          reference["preview_frame_sha256"] == resumed["preview_frame_sha256"] == preview["preview_frame_sha256"],
          "Capacity fresh-process, checkpoint, edits or public frame evidence differs")
    return dict(
        exact_checkpoint=True, exact_population_edits=True, exact_float32_rgb=True, public_png_verified=True,
        dimensions=list(case.size), cli_processes=4, compared_tensors=resumed["tensor_count"],
        executed_updates=[case.endpoint, case.prefix, case.endpoint-case.prefix],
        initial_population=case.initial_population, unique_train_views=case.endpoint,
        source_image_reads=0, dev_reads=0, final_reads=0, events=reference["events"],
        last_training_loss=reference["last_loss"], reference_updates_per_second=case.endpoint/reference["training_seconds"],
        public_preview_diagnostics=preview["diagnostics"], public_preview_resources=preview["preview_resources"],
        max_process_rss_bytes=max(row["rss_bytes"] for row in processes.values()), rows=processes,
    )


def initial_footprint(case, tensors, fixture):
    """Conservative host-only cross-check using a float64 projection and eigensolver."""
    means, scales, quaternions = (tensors[k] for k in ("means", "scales", "quaternions"))
    check(means.shape == (case.initial_population, 3) and np.all(scales == scales[:, :1]) and
          np.all(quaternions == [1, 0, 0, 0]), "Initial footprint requires the exact isotropic fixture")
    means = means.astype(np.float64)
    variance = np.square(np.exp(scales[:, 0].astype(np.float64)))
    limits = (np.array(case.size) + 15) // 16 - 1
    counts, upper_bins = [], []
    for pose, intr in zip(tensors["W2C"].astype(np.float64), tensors["intrinsics"], strict=True):
        rotation = pose[:3, :3]
        x, y, depth = (np.einsum("nj,ij->ni", means, rotation) + pose[:3, 3]).T
        keep = depth.astype(np.float32) > np.float32(.01)
        check(np.isfinite(depth).all() and np.any(keep), "Initial projected depth is unsafe")
        fx, fy, cx, cy = intr
        x, y, z = x[keep], y[keep], depth[keep]
        xy = np.column_stack((fx*x/z + cx, fy*y/z + cy))
        gradient = np.zeros((len(x), 2, 3), dtype=np.float64)
        gradient[:, 0, 0], gradient[:, 1, 1] = fx/z, fy/z
        gradient[:, 0, 2], gradient[:, 1, 2] = -fx*x/z**2, -fy*y/z**2
        axes = gradient @ rotation
        cov = (axes @ np.swapaxes(axes, 1, 2)) * variance[keep, None, None] + .3*np.eye(2)
        largest = np.linalg.eigvalsh(cov)[:, 1]
        padded = np.minimum(np.ceil(3*np.sqrt(largest)), 1000)[:, None] + 1
        lower = np.clip(np.floor((xy-padded)/16), 0, limits)
        upper = np.clip(np.floor((xy+padded)/16), 0, limits)
        counts.append(int(np.sum(np.prod(upper-lower+1, axis=1))))
        z32 = depth.astype(np.float32)
        lower_z, upper_z = np.min(z32), np.max(z32)
        top_bin = ((np.max(z32[keep])-lower_z) / (upper_z-lower_z+np.float32(1e-6))) * np.float32(0xFFFFFFFF)
        upper_bins.append(float(top_bin))
    sweep = read(SWEEP)
    ceiling, target = sweep["absolute_runtime_cap"], sweep["padded_interaction_target"]
    check(len(counts) == 255 and 0 < max(counts) <= target < ceiling == 2_000_000 and
          all(0 <= depth_bin < 2**32 for depth_bin in upper_bins), "Independent initial footprint gate failed")
    return dict(views=len(counts), projection="float64 Jacobian and eigensolver plus one-pixel padding",
                maximum_padded_interactions=max(counts), runtime_interaction_cap=ceiling,
                maximum_float32_depth_bin=max(upper_bins),
                frozen_maximum_padded_interactions=fixture["initial_projection"]["max_padded_interactions"])


def main():
    sys.path.insert(0, str(ROOT))
    cli = parser()
    cli.add_argument("--stage", choices=tuple(CASES))
    cli.add_argument("--cpu-preflight", action="store_true")
    args = cli.parse_args()
    if args.worker:
        return worker(args)
    if args.stage is None:
        cli.error("--stage is required")
    case = CASES[args.stage]
    if args.cpu_preflight:
        from mlx_gs import prepared_train, prepared_train_streamed

        fixture = prepared(case)
        argv = [sys.executable, "-E", "-m", case.module, *train_args(*fixture), "--validate-only"]
        validation = subprocess.run(argv, cwd=ROOT, capture_output=True, text=True, check=True, timeout=60)
        receipt = json.loads(validation.stdout)
        check(receipt["status"] == "PASS" and receipt["identity"] == fixture[2]["descriptor_sha256"] and
              receipt["training_views"] == 255, "Public capacity validation differs")
        if case.streamed:
            with prepared_train_streamed.open_prepared(fixture[0], fixture[2]["descriptor_sha256"], fixture[1]) as (_, tensors):
                forecast = initial_footprint(case, tensors, fixture[2])
        else:
            _, tensors = prepared_train.load_prepared(fixture[0], fixture[2]["descriptor_sha256"], fixture[1])
            forecast = initial_footprint(case, tensors, fixture[2])
        write_report(args.out, dict(status="PASS", jobs=jobs(case.stage), validation=receipt, initial_footprint=forecast))
        return 0
    check(args.resume_from is None and args.stop_after is None, "Capacity test requires a fresh complete matrix")
    with (patch.object(admission, "CEILING", GPU_CEILING),
          patch.object(training_lease, "stable_gate", shared_admission)):
        return campaign(args, case.stage, Path(__file__).name, jobs, summarize, (
            *SOURCES, CONTRACT, "prepare_phase346_347_kitchen_capacity.py",
            "freeze_phase334_kitchen_scoring.py", "run_phase181_matched_capacity.py", "run_phase297_replay.py",
            "run_phase331_kitchen_three_arm.py", "run_phase334_kitchen_final.py", "run_phase336_prepared_training.py",
            "run_phase337_prepared_process_restart.py", "run_phase338_prepared_resolution_capacity.py",
            "phase291_320/phase331_kitchen_three_arm_readback.json",
            "phase291_320/kitchen_initial_capacity_sweep_readback.json", "phase291_320/wheels.json",
            *("../../../../" + path for path in PINS),
        ))


if __name__ == "__main__":
    sys.exit(main())
