"""Compare a full corrected SH0 training budget with cold authenticated restarts."""
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import sleep
from unittest.mock import patch

import phase191_training_lease as training_lease
import run_phase181_matched_capacity as admission
from phase138_checkpoint import hash_inventory
from phase140_gpu_lease import require_inherited_lease
from phase147_evidence import identity as job_identity, indexed
from qualification_common import ROOT, digest, invariants, inventory, metadata, write_report
from run_phase140_143 import label
from run_phase164_dense import parser
from run_phase231_foundation import campaign
from run_phase297_replay import check
from run_phase334_kitchen_final import DOC, GPU_CEILING, shared_admission
from run_phase336_prepared_training import PREVIEW_CAMERA
from run_phase337_prepared_process_restart import child, prior, read
from run_phase343_keyfix_training import EXTRA_SOURCES
from run_phase345_corrected_streams import BACKEND, DESCRIPTORS, MODULE, checkpoint_identity, codec, inputs, preview

STAGE = "353"
LIMIT = 600
ORIGIN = "25ed362782bf1c4bb3a500ac5eaa519882ae5408c7f4f0ac05c137cee65521bc"
ORIGIN_RECEIPT = "853c72b05399bcf7cf17c9a0acb47e04b7162105450ec3de16e2fb803fea41dd"
PREFIX = "bfa5f39475c0f0f8a66dbf19974ed28f62d9a047e1b2c73edc54c5d3136c27a4"
PREFIX_RECEIPT = "8e3e316fc1b9c6afc6c2a1b02c12032e8596d00303d3d5046f3648420bc8ceea"
PREFIX_FOLDER = "real_kitchen_4096x640x480_1_before-edit.private"
ORIGIN_PREVIEW = "e990705cd31f34cc6780423be28965485c09524f57c139bcabb0867679773137"
SEGMENTS = ((0, LIMIT), (121, 239), (239, 255), (255, 510), (510, LIMIT))
EXPECTED_EDITS = (120, 240, 360, 480, 600)
PINS = {
    "mlx_gs/prepared_train.py": "c18ea09f907cd3c4217b67a7753c95591e8d793c2030322587f8c3b6c27dfca5",
    "mlx_gs/prepared_train_streamed.py": "2625fa6b61562a924286e9618aa4682bf941ff6f50c156da128fd8c441d47236",
    "mlx_gs/preview_checkpoint.py": "dc782aa3c306fba060597f50475649914d3eea61ccdce2ff6712ba87a0996c32",
}


def state(folder, identity):
    header, arrays = codec.load(folder / "model.splat", identity)
    check(len(arrays) == 19, "Unexpected checkpoint tensor count")
    return header, arrays


def origin(identity, order):
    folder = Path(os.environ["PHASE353_ORIGIN"]).resolve(strict=True)
    check(all(digest(folder / name) == sha for name, sha in (
        ("model.splat", ORIGIN), ("receipt.json", ORIGIN_RECEIPT), ("preview.json", ORIGIN_PREVIEW))),
        "Phase 345 restart artifacts differ")
    header, _ = state(folder, identity)
    receipt = read(folder / "receipt.json")
    check(header["steps"] == receipt["step"] == 121 and header["runtime"]["edits"] == 1 and
          receipt["identity"] == identity and receipt["checkpoint_sha256"] == ORIGIN and
          [event["step"] for event in receipt["events"]] == [120], "Phase 345 restored state differs")
    prefix_path = folder.parent / PREFIX_FOLDER / "receipt.json"
    check(digest(prefix_path) == PREFIX_RECEIPT, "Phase 345 actual prefix receipt differs")
    prefix = read(prefix_path)
    retained_indices = prefix["view_indices"] + receipt["view_indices"]
    check(prefix["status"] == receipt["status"] == "PASS" and prefix["identity"] == identity and
          prefix["start_step"] == 0 and prefix["step"] == receipt["start_step"] == 119 and
          prefix["checkpoint_sha256"] == receipt["resume_sha256"] == PREFIX and not prefix["events"] and
          prefix["view_indices"] == order[:119] and receipt["view_indices"] == order[119:121] and
          retained_indices == order[:121], "Phase 345 retained process exposure differs")
    return folder, receipt, retained_indices


def jobs(stage):
    check(stage == STAGE and GPU_CEILING == 15 and
          all(digest(ROOT / path) == sha for path, sha in PINS.items()), "Frozen Phase 353 sources or policy differ")
    _, _, spec = inputs("kitchen")
    raw = DESCRIPTORS["kitchen"]
    origin(checkpoint_identity(raw), spec["sampler_order"])
    check(spec["size"] == [640, 480] and len(spec["views"]) == 255 and all(
        view["role"] == "train" for view in spec["views"]), "Unexpected Phase 353 prepared cohort")
    return [dict(stage=stage, kind="real", workload="full-budget", density="4096x640x480", block=block,
                 mode="reference" if block == 0 else "preview" if block == len(SEGMENTS) else f"to-{end}",
                 start=start, end=end, seed=spec["seed"], descriptor_sha256=raw,
                 prepared_sha256=spec["prepared_sha256"], origin_sha256=ORIGIN, gpu_ceiling=GPU_CEILING)
            for block, (start, end) in enumerate((*SEGMENTS, (LIMIT, LIMIT)))]


def base_args(descriptor, storage, raw):
    return ["--descriptor", str(descriptor), "--descriptor-sha256", raw, "--prepared", str(storage)]


def compare_endpoints(ref, actual, identity):
    expected, ref_arrays = state(ref, identity)
    header, arrays = state(actual, identity)
    check(expected == header and ref_arrays.keys() == arrays.keys() and all(
        ref_arrays[key].tobytes() == arrays[key].tobytes() for key in arrays),
        "Restored SH0 state differs from uninterrupted at step 600")


def cap_refusal(descriptor, storage, raw, model, sha, directory):
    out = directory / "rejected-601"
    check(not os.path.lexists(out), "Cap rejection output path is already occupied")
    argv = [sys.executable, "-E", "-m", MODULE, *base_args(descriptor, storage, raw), "--resume", str(model),
            "--resume-sha256", sha, "--out", str(out), "--steps", "1"]
    run = subprocess.run(argv, cwd=ROOT, capture_output=True, timeout=60)
    diagnostic = "Streamed prepared training failed: Resumed run would exceed the 600-step limit"
    check(run.returncode == 1 and not run.stdout and run.stderr.decode().strip() == diagnostic and
          not os.path.lexists(out) and digest(model) == sha, "Step 601 rejection did not preserve the checkpoint")
    return dict(exit_code=run.returncode, diagnostic=diagnostic, output_created=False,
                input_checkpoint_sha256=sha)


def execute(directory, job, fd):
    descriptor, storage, spec = inputs("kitchen")
    raw = job["descriptor_sha256"]
    identity = checkpoint_identity(raw)
    name = label(job)
    out = directory / f"{name}.private"
    siblings = jobs(STAGE)
    start, end = job["start"], job["end"]
    provenance = {key: spec[key] for key in ("protocol_sha256", "prepared_sha256")}
    if job["mode"] == "preview":
        resumed_dir, resumed = prior(directory, siblings[-2])
        run = child(directory, name, fd, "mlx_gs.preview_checkpoint", [
            "--descriptor", str(resumed_dir / "preview.json"), "--descriptor-sha256",
            resumed["preview_descriptor_sha256"], "--checkpoint", str(resumed_dir / "model.splat"),
            "--out", str(out)])
        rec = read(out / "receipt.json")
        check(rec["renderer"] == preview.KEYFIX_RENDERER and rec["version"] == 2 and rec["role"] == "train" and
              rec["size"] == spec["size"] and rec["camera_id"] == PREVIEW_CAMERA and rec["step"] == LIMIT and
              rec["checkpoint_sha256"] == resumed["checkpoint_sha256"] and rec["provenance"] == provenance and
              rec["descriptor_sha256"] == resumed["preview_descriptor_sha256"] and
              rec["frame_sha256"] == resumed["preview_frame_sha256"] and
              rec["render"]["interactions"] == resumed["preview_interactions"] and
              rec["png_sha256"] == digest(out / "preview.png"), "Public step-600 preview differs")
        result = dict(png_sha256=rec["png_sha256"], preview_frame_sha256=rec["frame_sha256"],
                      cap_refusal=cap_refusal(descriptor, storage, raw, resumed_dir / "model.splat",
                                             resumed["checkpoint_sha256"], directory))
    else:
        argv = [*base_args(descriptor, storage, raw), "--out", str(out), "--steps", str(end-start),
                "--preview-camera", PREVIEW_CAMERA]
        resume_sha = None
        if start:
            if job["block"] == 1:
                parent, previous, _ = origin(identity, spec["sampler_order"])
            else:
                parent, previous = prior(directory, siblings[job["block"] - 1])
            resume_sha = previous["checkpoint_sha256"]
            argv += ["--resume", str(parent / "model.splat"), "--resume-sha256", resume_sha]
        run = child(directory, name, fd, MODULE, argv)
        rec = read(out / "receipt.json")
        header, _ = state(out, identity)
        runtime = header["runtime"]
        order = spec["sampler_order"]
        slots = [order[step % len(order)] for step in range(start, end)]
        edits = [value for value in EXPECTED_EDITS if start < value <= end]
        frame = read(out / "preview.json")
        check(rec["version"] == 3 and rec["backend"] == BACKEND and rec["training_descriptor_sha256"] == raw and
              rec["mode"] == "training" and rec["target_validation"] == "consumed_views" and
              rec["training_views"] == len(order) and rec["seed"] == runtime["seed"] == spec["seed"] and
              rec["prepared_sha256"] == spec["prepared_sha256"] and rec["protocol_sha256"] == spec["protocol_sha256"] and
              rec.get("resume_sha256") == resume_sha and rec["start_step"] == start and
              rec["step"] == header["steps"] == end and rec["checkpoint_sha256"] == digest(out / "model.splat") and
              runtime["sampler_order"] == order and rec["population"] == header["population"] and
              rec["view_indices"] == slots and math.isfinite(rec["last_loss"]) and
              0 < rec["training_seconds"] <= run["wall_seconds"] and
              [event["step"] for event in rec["events"]] == edits and rec["edits"] == runtime["edits"] == end // 120 and
              all(event["cloned"] + event["split"] + event["pruned"] > 0 and
                  event["after"] == event["before"] + event["cloned"] + event["split"] - event["pruned"]
                  for event in rec["events"]) and
              frame["version"] == 2 and frame["renderer"] == preview.KEYFIX_RENDERER and frame["identity"] == identity and
              frame["provenance"] == provenance and frame["checkpoint_sha256"] == rec["checkpoint_sha256"] and
              frame["camera"]["id"] == PREVIEW_CAMERA and rec["preview_descriptor_sha256"] == digest(out / "preview.json"),
              "Full-budget segment state, sampler, edits or preview binding differs")
        if start and end == LIMIT:
            ref, uninterrupted = prior(directory, siblings[0])
            compare_endpoints(ref, out, identity)
            check(all(rec[key] == uninterrupted[key] for key in (
                "checkpoint_sha256", "preview_descriptor_sha256", "preview_frame_sha256", "last_loss")),
                "Full-budget restored output hashes differ")
        result = {key: rec[key] for key in ("start_step", "step", "last_loss", "training_seconds", "view_indices",
                  "preview_frame_sha256", "preview_descriptor_sha256", "preview_interactions", "population", "events")}
        result["next_id"] = runtime["next_id"]
    check(rec["status"] == "PASS" and rec["identity"] == identity and rec == read(directory / f"{name}.stdout.json"),
          "Public CLI output differs from its receipt")
    return dict(**run, **result, identity=identity, checkpoint_sha256=rec["checkpoint_sha256"],
                receipt_sha256=digest(out / "receipt.json"))


def worker(args):
    fd = require_inherited_lease()
    job = json.loads(args.worker)
    check(job in jobs(STAGE), "Unexpected full-budget worker")
    wheels = read(args.out.parent / "wheel_cache_manifest.json")
    check(wheels == read(DOC / "wheels.json") and not wheels["missing"], "Isolated wheels differ")
    try:
        result = execute(args.out.parent, job, fd)
    finally:
        sleep(4)
    write_report(args.out, dict(status="PASS", job=job, invariants=invariants(), runtime=metadata(),
                               dependency_inventory_sha=hash_inventory(inventory()), result=result,
                               output_checksums={key: result[key] for key in ("receipt_sha256", "stdout_sha256", "stderr_sha256")}))
    return 0


def summarize(rows, stage):
    expected = jobs(stage)
    results = indexed(rows, expected)
    children = [results[job_identity(job)]["result"] for job in expected]
    cli = {row["cli_pid"] for row in children}
    wrappers = {row["worker_pid"] for row in children}
    _, _, spec = inputs("kitchen")
    _, initial, earlier_views = origin(checkpoint_identity(DESCRIPTORS["kitchen"]), spec["sampler_order"])
    check(len(cli) == len(wrappers) == 6 and not cli & wrappers and
          all(row["lease_inherited"] and row["returncode"] == 0 for row in children) and
          [*initial["events"], *(event for row in children[1:-1] for event in row["events"])] == children[0]["events"] and
          [*earlier_views, *(index for row in children[1:-1] for index in row["view_indices"])] == children[0]["view_indices"],
          "Exact schedule, population edit events and distinct leased processes required")
    return dict(fresh_cli_processes=6, new_training_updates=1079, endpoint=LIMIT, tensor_count=19,
                dev_reads=0, final_reads=0, rows=children)


def main():
    cli = parser()
    cli.add_argument("--cpu-preflight", action="store_true")
    args = cli.parse_args()
    if args.worker:
        return worker(args)
    if args.cpu_preflight:
        expected = jobs(STAGE)
        descriptor, storage, spec = inputs("kitchen")
        raw = DESCRIPTORS["kitchen"]
        identity = checkpoint_identity(raw)
        predecessor, _, retained = origin(identity, spec["sampler_order"])
        argv = [sys.executable, "-E", "-m", MODULE, *base_args(descriptor, storage, raw), "--validate-only",
                "--resume", str(predecessor / "model.splat"), "--resume-sha256", ORIGIN]
        receipt = json.loads(subprocess.run(argv, cwd=ROOT, capture_output=True, check=True, timeout=60).stdout)
        check(receipt["target_validation"] == "all_views" and receipt["training_views"] == 255 and
              receipt["identity"] == identity and receipt["start_step"] == 121 and receipt["resume_sha256"] == ORIGIN,
              "CPU archive validation differs")
        with TemporaryDirectory(prefix="phase353-cap-preflight-") as temp:
            folder = Path(temp)
            surrogate = folder / "surrogate.splat"
            header, arrays = state(predecessor, identity)
            codec.save(surrogate, identity, LIMIT, header["runtime"], arrays)
            refusal = cap_refusal(descriptor, storage, raw, surrogate, digest(surrogate), folder)
        write_report(args.out, dict(status="PASS", jobs=expected, validation=receipt, surrogate_cap_refusal=refusal,
                                    retained_prefix_receipt_sha256=PREFIX_RECEIPT,
                                    retained_resume_receipt_sha256=ORIGIN_RECEIPT, retained_views=len(retained)))
        return 0
    check(args.resume_from is None and args.stop_after is None, "Full-budget comparison requires six fresh workers")
    sources = (*EXTRA_SOURCES, "run_phase345_corrected_streams.py", "run_phase336_prepared_training.py",
               "run_phase337_prepared_process_restart.py", "phase291_320/phase341_streamed_fixture_readback.json",
               "phase291_320/phase342_streamed_benchmark_readback.json",
               "phase291_320/PHASE353_FULL_BUDGET_RESTART_CONTRACT.md",
               "../../../../mlx_gs/training/practical_checkpoint.py", *(f"../../../../{path}" for path in PINS))
    with (patch.object(admission, "CEILING", GPU_CEILING),
          patch.object(training_lease, "stable_gate", shared_admission)):
        return campaign(args, STAGE, Path(__file__).name, jobs, summarize, sources)


if __name__ == "__main__":
    sys.exit(main())
