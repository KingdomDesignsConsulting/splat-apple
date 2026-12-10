"""Exercise the prepared trainer's public checkpoint, resume and preview entry points."""

from contextlib import redirect_stdout
from hashlib import sha256
from io import BytesIO, StringIO
import json
import math
import os
from pathlib import Path
import sys
from time import perf_counter, sleep
from unittest.mock import patch

import numpy as np

import phase191_training_lease as training_lease
import run_phase181_matched_capacity as admission
from freeze_phase334_kitchen_scoring import checked_report, group
from phase138_checkpoint import hash_inventory
from phase140_gpu_lease import require_inherited_lease
from phase147_evidence import indexed
from qualification_common import ROOT, digest, invariants, inventory, metadata, write_report
from run_phase164_dense import parser
from run_phase231_foundation import campaign
from run_phase261_integrated import SOURCES
from run_phase297_replay import check, resource
from run_phase331_kitchen_three_arm import inputset, view_sets
from run_phase334_kitchen_final import DOC, GPU_CEILING, MAP_SHA, P331, P331_SHA, shared_admission

STAGE = "336"
SEED = 20402
PREVIEW_CAMERA = "train-0090"
BEFORE_EDIT, EDIT, END = 119, 120, 121
CONTRACT = "phase291_320/PHASE336_PREPARED_TRAINING_CONTRACT.md"
SOURCE_ROLE = "derivative-shuffle"


def origin():
    check(digest(P331) == P331_SHA, "Published parent readback differs")
    proof = json.loads(P331.read_text())
    report = Path(os.environ["KITCHEN_PHASE331_REPORT"])
    base, protocol, prepared = inputset()
    check(digest(report) == proof["report_sha256"] and digest(base / "receipt.json") == proof["inputset_sha256"] and
          prepared["map_receipt_sha256"] == MAP_SHA, "Prepared parent source differs")
    train, _ = view_sets(protocol)
    raw, _ = checked_report(report, 331)
    parent = group(raw)[SEED, SOURCE_ROLE]
    sampler = parent["result"]["result"]["sampler"]["indices"]
    check(sorted(sampler) == list(range(255)), "Frozen shuffle is not a training-only permutation")
    bundle = base / f"seed-{SEED}"
    frozen = prepared["bundles"][str(SEED)]
    init = bundle / "initial_state.npz"
    check(digest(init) == frozen["initial_state_sha256"] and digest(bundle / "receipt.json") == frozen["receipt_sha256"],
          "Frozen Kitchen starting arrays differ")
    receipt = json.loads((bundle / "receipt.json").read_text())
    check(receipt["final_reads"] == 0 and receipt["camera_order"][:255] == [r["name"] for r in train] and
          receipt["role_order"][:255] == ["train"] * 255, "Camera order or scope differs")
    lineage = dict(phase331_report_sha256=digest(report), phase331_inputset_sha256=digest(base / "receipt.json"),
                   map_receipt_sha256=MAP_SHA, original_prepared_sha256=digest(init),
                   original_worker_sha256=parent["checkpoint"]["report_sha"], protocol_sha256=digest(protocol))
    return train, sampler, init, lineage


def exact_json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode() + b"\n"


def prepare(directory):
    from PIL import Image
    from mlx_gs.training.practical_checkpoint import FIELDS

    train, sampler, init, origin_identity = origin()
    image_root = Path(os.environ["KITCHEN_PHASE329_TRAIN_IMAGES"]).resolve(strict=True)
    map_receipt = image_root.parent / "receipt.json"
    check(image_root.name == "train_images" and digest(map_receipt) == MAP_SHA,
          "Expected the exact Phase 329 train-only staging directory")
    frozen_map = json.loads(map_receipt.read_text())
    check(frozen_map["heldout_image_reads"] == 0 and frozen_map["registered_names"] == [r["name"] for r in train] and
          {r["name"]: r["sha256"] for r in frozen_map["training_views"]} ==
          {r["name"]: r["sha256"] for r in train}, "Training image inventory differs")
    height, width = 192, 256
    targets = np.empty((255, height, width, 3), dtype=np.uint8)
    for index, row in enumerate(train):
        path = image_root / row["name"]
        check(not path.is_symlink() and path.is_file(), "Staged training image must be a regular file")
        content = path.read_bytes()
        check(sha256(content).hexdigest() == row["sha256"], "Staged training image differs")
        with Image.open(BytesIO(content)) as image:
            check(list(image.size) == row["image_size"], "Staged training image size differs")
            targets[index] = np.asarray(image.convert("RGB").resize((width, height), Image.Resampling.LANCZOS))
    with np.load(init, allow_pickle=False) as arrays:
        params = {key: arrays[key] for key in FIELDS}
        w2c = arrays["W2C"][:255]
        intrinsics = arrays["intrinsics"][:255].astype(np.float64)
    directory.mkdir()
    prepared_path = directory / "prepared.npz"
    with prepared_path.open("xb") as file:
        np.savez(file, **params, W2C=w2c, intrinsics=intrinsics, targets=targets)
    prepared_sha = digest(prepared_path)
    spec = dict(version=1, backend="deterministic-sh0-v1", seed=SEED, size=[width, height],
                prepared_sha256=prepared_sha, protocol_sha256=origin_identity["protocol_sha256"],
                sampler_order=sampler, views=[dict(id=f"train-{i:04d}", role="train") for i in range(255)])
    descriptor = directory / "descriptor.json"
    with descriptor.open("xb") as file:
        file.write(exact_json(spec))
    receipt = dict(status="PASS", phase=int(STAGE), seed=SEED, **origin_identity,
                   descriptor_sha256=digest(descriptor), prepared_sha256=prepared_sha,
                   train_reads=255, dev_reads=0, final_reads=0)
    write_report(directory / "receipt.json", receipt)
    print(digest(directory / "receipt.json"))


def prepared():
    directory = Path(os.environ["KITCHEN_PHASE336_PREPARED"]).resolve(strict=True)
    receipt_path = directory / "receipt.json"
    check(digest(receipt_path) == os.environ["KITCHEN_PHASE336_PREPARED_SHA256"], "Prepared fixture receipt differs")
    receipt = json.loads(receipt_path.read_text())
    descriptor, bundle = (directory / name for name in ("descriptor.json", "prepared.npz"))
    _, sampler, _, identity = origin()
    spec = json.loads(descriptor.read_text())
    check(all(receipt[k] == v for k, v in identity.items()) and receipt["phase"] == int(STAGE) and
          receipt["seed"] == SEED and receipt["status"] == "PASS" and
          receipt["train_reads"] == 255 and receipt["dev_reads"] == receipt["final_reads"] == 0 and
          digest(descriptor) == receipt["descriptor_sha256"] and
          digest(bundle) == receipt["prepared_sha256"] == spec["prepared_sha256"] and
          spec["protocol_sha256"] == identity["protocol_sha256"] and spec["sampler_order"] == sampler and
          spec["views"] == [dict(id=f"train-{i:04d}", role="train") for i in range(255)], "Prepared fixture differs")
    return descriptor, bundle, receipt


def jobs(stage):
    check(stage == STAGE, "Prepared training stage differs")
    _, _, receipt = prepared()
    return [dict(stage=stage, kind="real", workload="kitchen-prepared", density="4096x256x192", block=0,
                 mode="public-resume", seed=SEED, gpu_ceiling=GPU_CEILING,
                 descriptor_sha256=receipt["descriptor_sha256"], prepared_sha256=receipt["prepared_sha256"],
                 fixture_receipt_sha256=os.environ["KITCHEN_PHASE336_PREPARED_SHA256"], before_edit=BEFORE_EDIT,
                 edit=EDIT, endpoint=END, train_views=255, preview_camera=PREVIEW_CAMERA)]


def train_args(descriptor, bundle, receipt):
    return ["--descriptor", str(descriptor), "--descriptor-sha256", receipt["descriptor_sha256"],
            "--prepared", str(bundle)]


def invoke(main, argv):
    output = StringIO()
    with redirect_stdout(output):
        check(main(argv) == 0, "Public command failed")
    value = json.loads(output.getvalue())
    check(value["status"] == "PASS", "Public command did not complete")
    return value


def train_leg(mx, output, base, count, start_step, identity, resume_from=None):
    from mlx_gs import prepared_train
    from mlx_gs.training import practical_checkpoint as codec

    argv = [*base, "--out", str(output), "--steps", str(count), "--preview-camera", PREVIEW_CAMERA]
    if resume_from is not None:
        argv.extend(["--resume", str(resume_from), "--resume-sha256", digest(resume_from)])
    before = resource(mx)
    mx.reset_peak_memory()
    start = perf_counter()
    client = invoke(prepared_train.main, argv)
    wall = perf_counter() - start
    after = resource(mx)
    receipt_path = output / "receipt.json"
    receipt = json.loads(receipt_path.read_text())
    saved, preview = output / "model.splat", output / "preview.json"
    header, arrays = codec.load(saved, identity)
    check(receipt == client and receipt["identity"] == identity and receipt["start_step"] == start_step and
          receipt["step"] == header["steps"] == start_step + count and receipt["population"] == header["population"] and
          receipt["checkpoint_sha256"] == digest(saved) and receipt["preview_descriptor_sha256"] == digest(preview),
          "Public training receipt differs from the checkpoint")
    check(math.isfinite(wall) and wall > 0, "Invalid end-to-end training clock")
    return dict(receipt=receipt, receipt_sha256=digest(receipt_path), wall_seconds=wall,
                resources=[before, after], state_sha256=sha256(exact_json(header)).hexdigest(),
                tensor_count=len(arrays)), (header, arrays)


def preview_leg(mx, output, trained, summary):
    from PIL import Image
    from mlx_gs import preview_checkpoint

    before = resource(mx)
    mx.reset_peak_memory()
    start = perf_counter()
    preview = trained / "preview.json"
    model = trained / "model.splat"
    argv = ["--descriptor", str(preview), "--descriptor-sha256", digest(preview),
            "--checkpoint", str(model), "--out", str(output)]
    client = invoke(preview_checkpoint.main, argv)
    wall = perf_counter() - start
    after = resource(mx)
    receipt_path = output / "receipt.json"
    receipt = json.loads(receipt_path.read_text())
    png = output / "preview.png"
    expect = summary["receipt"]
    check(receipt == client and receipt["identity"] == expect["identity"] and
          receipt["checkpoint_sha256"] == expect["checkpoint_sha256"] and
          receipt["frame_sha256"] == expect["preview_frame_sha256"] and
          receipt["render"]["interactions"] == expect["preview_interactions"] and
          receipt["descriptor_sha256"] == expect["preview_descriptor_sha256"] and
          receipt["size"] == [256, 192] and receipt["step"] == END and receipt["camera_id"] == PREVIEW_CAMERA and
          receipt["role"] == "train" and receipt["png_sha256"] == digest(png) and math.isfinite(wall) and wall > 0,
          "Public preview receipt differs from its training source or PNG")
    with Image.open(png) as image:
        check(image.mode == "RGB" and image.size == (256, 192), "Public preview image dimensions differ")
        decoded = np.array(image)
    return dict(receipt=receipt, receipt_sha256=digest(receipt_path), wall_seconds=wall,
                resources=[before, after], decoded_rgb_sha256=sha256(decoded.tobytes()).hexdigest())


def physical(mx, job, private):
    descriptor, bundle, receipt = prepared()
    base = train_args(descriptor, bundle, receipt)
    identity = job["descriptor_sha256"]
    order = json.loads(descriptor.read_text())["sampler_order"]
    private.mkdir()
    reference, before_edit, resumed = (private / key for key in ("reference", "before-edit", "resumed"))
    ref_run, (ref_header, ref_arrays) = train_leg(mx, reference, base, END, 0, identity)
    split_run, (mid, _) = train_leg(mx, before_edit, base, BEFORE_EDIT, 0, identity)
    resumed_run, (end, end_arrays) = train_leg(mx, resumed, base, END - BEFORE_EDIT, BEFORE_EDIT, identity,
                                              resume_from=before_edit / "model.splat")
    ref = ref_run["receipt"]
    split = split_run["receipt"]
    resumed_receipt = resumed_run["receipt"]
    check(ref["view_indices"] == order[:END] and split["view_indices"] == order[:BEFORE_EDIT] and
          resumed_receipt["view_indices"] == order[BEFORE_EDIT:END] and
          resumed_receipt["resume_sha256"] == split["checkpoint_sha256"] and
          all(header["runtime"]["sampler_order"] == order and header["runtime"]["seed"] == SEED
              for header in (ref_header, mid, end)), "Training view exposure differs")
    events = ref["events"]
    check(mid["runtime"]["edits"] == split["edits"] == 0 and split["events"] == [] and
          end["runtime"]["edits"] == ref_header["runtime"]["edits"] == ref["edits"] == resumed_receipt["edits"] == 1 and
          len(events) == 1 and events == resumed_receipt["events"] and events[0]["step"] == EDIT and
          events[0]["before"] == mid["population"] and events[0]["after"] == end["population"] and
          events[0]["next_id"] == end["runtime"]["next_id"] and
          sum(events[0][key] for key in ("cloned", "split", "pruned")) > 0,
          "The scheduled population edit was not reproduced exactly")
    check(ref_header == end and ref_arrays.keys() == end_arrays.keys() and
          all(np.array_equal(ref_arrays[key], end_arrays[key]) for key in ref_arrays) and
          ref["checkpoint_sha256"] == resumed_receipt["checkpoint_sha256"],
          "Resumed full checkpoint differs")
    check(ref["preview_descriptor_sha256"] == resumed_receipt["preview_descriptor_sha256"],
          "Resumed preview camera or linkage differs")
    ref_preview = preview_leg(mx, private / "reference-preview", reference, ref_run)
    resumed_preview = preview_leg(mx, private / "resumed-preview", resumed, resumed_run)
    a, b = ref_preview["receipt"], resumed_preview["receipt"]
    check(a["frame_sha256"] == b["frame_sha256"] and a["png_sha256"] == b["png_sha256"] and
          ref_preview["decoded_rgb_sha256"] == resumed_preview["decoded_rgb_sha256"],
          "Resumed float32 RGB or decoded PNG differs")
    return dict(
        exact_checkpoint=True, exact_population_edit=True, exact_float32_rgb=True, exact_png=True,
        compared_tensors=len(ref_arrays), executed_updates=[END, BEFORE_EDIT, END-BEFORE_EDIT],
        unique_train_views=len(set(order[:END])), dev_reads=0, final_reads=0, edit=events[0],
        reference=ref_run, before_edit=split_run, resumed=resumed_run,
        reference_preview=ref_preview, resumed_preview=resumed_preview,
    )


def worker(args):
    require_inherited_lease()
    job = json.loads(args.worker)
    check(job in jobs(STAGE), "Unexpected prepared train worker")
    wheels = json.loads((args.out.parent / "wheel_cache_manifest.json").read_text())
    check(wheels == json.loads((DOC / "wheels.json").read_text()) and not wheels["missing"], "Isolated wheels differ")
    import mlx.core as mx

    mx.set_cache_limit(6 * 2**30)
    try:
        result = physical(mx, job, args.out.with_suffix(".private"))
    finally:
        sleep(4)
    checksums = {name: result[name]["receipt_sha256"] for name in
                 ("reference", "before_edit", "resumed", "reference_preview", "resumed_preview")}
    write_report(args.out, dict(status="PASS", job=job, invariants=invariants(), runtime=metadata(),
                               dependency_inventory_sha=hash_inventory(inventory()), result=result,
                               output_checksums=checksums))
    return 0


def summarize(rows, stage):
    row, = indexed(rows, jobs(stage)).values()
    result = row["result"]
    keys = ("exact_checkpoint", "exact_population_edit", "exact_float32_rgb", "exact_png")
    check(all(result[k] for k in keys), "Prepared workflow compatibility failed")
    phases = ("reference", "before_edit", "resumed", "reference_preview", "resumed_preview")
    samples = [sample for k in phases for sample in result[k]["resources"]]
    return dict(
        **{k: result[k] for k in keys}, edit=result["edit"], compared_tensors=result["compared_tensors"],
        executed_updates=result["executed_updates"], unique_train_views=result["unique_train_views"],
        dev_reads=result["dev_reads"], final_reads=result["final_reads"],
        checkpoints={k: result[k]["receipt"]["checkpoint_sha256"] for k in phases[:3]},
        preview_frame_sha256=result["reference_preview"]["receipt"]["frame_sha256"],
        preview_png_sha256=result["reference_preview"]["receipt"]["png_sha256"],
        wall_seconds={k: result[k]["wall_seconds"] for k in phases},
        peak_allocator_bytes=max(s["allocator"]["peak"] for s in samples),
        max_sampled_live_cache_bytes=max(s["allocator"]["active"] + s["allocator"]["cache"] for s in samples),
        min_sampled_free_pct=min(s["free_pct"] for s in samples),
    )


def main():
    sys.path.insert(0, str(ROOT))
    cli = parser()
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--prepare", action="store_true")
    mode.add_argument("--cpu-preflight", action="store_true")
    args = cli.parse_args()
    if args.worker:
        return worker(args)
    if args.prepare:
        prepare(args.out)
        return 0
    if args.cpu_preflight:
        from mlx_gs import prepared_train

        descriptor, bundle, receipt = prepared()
        validation = invoke(prepared_train.main, [*train_args(descriptor, bundle, receipt), "--validate-only"])
        check(validation["identity"] == receipt["descriptor_sha256"], "Public validation identity differs")
        write_report(args.out, dict(status="PASS", jobs=jobs(STAGE), validation=validation))
        return 0
    check(args.resume_from is None and args.stop_after is None, "Physical compatibility requires a fresh paired run")
    with (patch.object(admission, "CEILING", GPU_CEILING),
          patch.object(training_lease, "stable_gate", shared_admission)):
        return campaign(args, STAGE, Path(__file__).name, jobs, summarize, (
            *SOURCES, CONTRACT, "run_phase181_matched_capacity.py", "run_phase297_replay.py",
            "run_phase331_kitchen_three_arm.py", "run_phase334_kitchen_final.py", "freeze_phase334_kitchen_scoring.py",
            "phase291_320/phase331_kitchen_three_arm_readback.json", "phase291_320/wheels.json",
            "../../../../mlx_gs/prepared_train.py", "../../../../mlx_gs/preview_checkpoint.py",
            "../../../../mlx_gs/training/deterministic_shape.py",
        ))


if __name__ == "__main__":
    sys.exit(main())
