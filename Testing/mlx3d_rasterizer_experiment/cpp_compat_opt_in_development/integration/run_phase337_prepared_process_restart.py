"""Verify that the public train, resume and preview CLIs agree across fresh processes."""

from hashlib import sha256
import json
import math
import os
from pathlib import Path
import resource
import subprocess
import sys
from time import perf_counter, sleep
from unittest.mock import patch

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
from run_phase336_prepared_training import BEFORE_EDIT, END, PREVIEW_CAMERA, SEED, prepared, train_args

STAGE = "337"
CONTRACT = "phase291_320/PHASE337_PREPARED_PROCESS_RESTART_CONTRACT.md"
MODES = ("reference", "before-edit", "resumed", "preview")
P336 = DOC / "phase336_prepared_training_readback.json"
P336_SHA = "c8dd2ca691117269120681da8aed184e1083e9dea858fde2ef8fe879ac756167"


def read(path):
    return json.loads(path.read_text())


def parent():
    check(digest(P336) == P336_SHA, "Phase 336 independent replay evidence differs")
    evidence = read(P336)
    matrix = evidence["audit_result"]
    check(evidence["status"] == "VERIFIED" and evidence["phase"] == 336 and
          all(matrix[k] is True for k in ("exact_checkpoint", "exact_population_edit", "exact_float32_rgb",
                                           "exact_png")) and
          matrix["dev_reads"] == matrix["final_reads"] == 0, "Phase 336 replay is incomplete")
    return evidence


def jobs(stage):
    check(stage == STAGE, "Unexpected restart stage")
    _, _, receipt = prepared()
    evidence = parent()
    check(evidence["fixture_receipt_sha256"] == os.environ["KITCHEN_PHASE336_PREPARED_SHA256"] and
          evidence["descriptor_sha256"] == receipt["descriptor_sha256"], "Restart fixture differs from Phase 336")
    return [dict(
        stage=stage, kind="real", workload="prepared-restart", density="4096x256x192", block=block,
        mode=mode, seed=SEED, gpu_ceiling=GPU_CEILING, phase336_report_sha256=evidence["report_sha256"],
        descriptor_sha256=receipt["descriptor_sha256"], prepared_sha256=receipt["prepared_sha256"],
    ) for block, mode in enumerate(MODES)]


def prior(directory, job):
    name = label(job)
    manifest = read(directory / "manifest.json")
    with patch.object(admission, "CEILING", GPU_CEILING):
        marker, worker = admission.verify(directory, name, job, manifest)
    result = worker["result"]
    out = directory / f"{name}.private"
    check(Path(marker["original"]).resolve(strict=True) == directory.resolve(strict=True) and
          digest(out / "model.splat") == result["checkpoint_sha256"] and
          digest(out / "preview.json") == result["preview_descriptor_sha256"] and
          digest(out / "receipt.json") == result["receipt_sha256"],
          "Prior admitted child outputs differ")
    return out, result


def child(directory, name, lease_fd, module, args):
    with (directory / f"{name}.stdout.json").open("xb") as stdout, (directory / f"{name}.stderr.log").open("xb") as stderr:
        env = dict(os.environ, SPLAT_LEASE_FD=str(lease_fd), SPLAT_LEASE_PID=str(os.getpid()))
        check(resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss == 0, "Restart wrapper previously launched a child")
        start = perf_counter()
        with subprocess.Popen([sys.executable, "-E", "-m", module, *args], cwd=ROOT, env=env,
                              stdout=stdout, stderr=stderr, pass_fds=(lease_fd,)) as process:
            try:
                code = process.wait(timeout=240)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
                raise
        wall = perf_counter() - start
        usage = resource.getrusage(resource.RUSAGE_CHILDREN)
    check(require_inherited_lease() == lease_fd, "Parent lease changed during CLI execution")
    check(code == 0 and math.isfinite(wall) and wall > 0 and usage.ru_maxrss > 0, "Public CLI child did not complete")
    return dict(module=module, wall_seconds=wall, rss_bytes=usage.ru_maxrss, worker_pid=os.getpid(),
                cli_pid=process.pid, lease_inherited=True, returncode=code,
                stdout_sha256=digest(directory / f"{name}.stdout.json"),
                stderr_sha256=digest(directory / f"{name}.stderr.log"))


def train_cell(directory, job, lease_fd, prepared_paths):
    from mlx_gs.training import practical_checkpoint as codec

    descriptor, bundle, fixture = prepared_paths
    name = label(job)
    out = directory / f"{name}.private"
    mode = job["mode"]
    matrix = parent()["audit_result"]
    start, end = {"reference": (0, END), "before-edit": (0, BEFORE_EDIT), "resumed": (BEFORE_EDIT, END)}[mode]
    args = [*train_args(descriptor, bundle, fixture), "--out", str(out), "--steps", str(end-start),
            "--preview-camera", PREVIEW_CAMERA]
    parent_sha = None
    if mode == "resumed":
        previous_out, previous = prior(directory, jobs(STAGE)[1])
        parent_sha = previous["checkpoint_sha256"]
        args.extend(["--resume", str(previous_out / "model.splat"), "--resume-sha256", parent_sha])
    process = child(directory, name, lease_fd, "mlx_gs.prepared_train", args)
    receipt = read(out / "receipt.json")
    model = out / "model.splat"
    checkpoint_sha = digest(model)
    header, arrays = codec.load(model, job["descriptor_sha256"])
    order = read(descriptor)["sampler_order"]
    at_endpoint = end == END
    key = mode.replace("-", "_")
    check(receipt == read(directory / f"{name}.stdout.json") and receipt["status"] == "PASS" and
          receipt["identity"] == job["descriptor_sha256"] and receipt["prepared_sha256"] == job["prepared_sha256"] and
          receipt["start_step"] == start and receipt["step"] == header["steps"] == end and
          receipt.get("resume_sha256") == parent_sha and header["runtime"]["sampler_order"] == order and
          receipt["view_indices"] == order[start:end] and len(arrays) == 19 and
          receipt["edits"] == header["runtime"]["edits"] == int(at_endpoint) and
          receipt["events"] == ([matrix["edit"]] if at_endpoint else []) and
          receipt["checkpoint_sha256"] == checkpoint_sha == matrix["checkpoints"][key] and
          receipt["preview_descriptor_sha256"] == digest(out / "preview.json") and
          (not at_endpoint or receipt["preview_frame_sha256"] == matrix["preview_frame_sha256"]),
          "Fresh training command differs from Phase 336")
    return dict(**process, checkpoint_sha256=checkpoint_sha, receipt_sha256=digest(out / "receipt.json"),
                preview_descriptor_sha256=receipt["preview_descriptor_sha256"], preview_frame_sha256=receipt["preview_frame_sha256"],
                start_step=start, end_step=end, tensor_count=len(arrays), events=receipt["events"])


def preview_cell(directory, job, lease_fd):
    from PIL import Image

    reference, original = prior(directory, jobs(STAGE)[0])
    resumed, recovery = prior(directory, jobs(STAGE)[2])
    del reference
    name = label(job)
    out = directory / f"{name}.private"
    check(original["checkpoint_sha256"] == recovery["checkpoint_sha256"] and
          original["preview_descriptor_sha256"] == recovery["preview_descriptor_sha256"],
          "Fresh uninterrupted and resumed inputs differ")
    args = ["--descriptor", str(resumed / "preview.json"), "--descriptor-sha256",
            recovery["preview_descriptor_sha256"], "--checkpoint", str(resumed / "model.splat"), "--out", str(out)]
    process = child(directory, name, lease_fd, "mlx_gs.preview_checkpoint", args)
    receipt = read(out / "receipt.json")
    png = out / "preview.png"
    with Image.open(png) as image:
        check(image.mode == "RGB" and image.size == (256, 192), "Restart preview dimensions differ")
        decoded = sha256(image.tobytes()).hexdigest()
    evidence = parent()
    matrix = evidence["audit_result"]
    check(receipt == read(directory / f"{name}.stdout.json") and receipt["status"] == "PASS" and
          receipt["checkpoint_sha256"] == recovery["checkpoint_sha256"] and
          receipt["descriptor_sha256"] == recovery["preview_descriptor_sha256"] and
          receipt["step"] == END and receipt["camera_id"] == PREVIEW_CAMERA and receipt["role"] == "train" and
          receipt["frame_sha256"] == recovery["preview_frame_sha256"] == matrix["preview_frame_sha256"] and
          receipt["png_sha256"] == digest(png) == matrix["preview_png_sha256"] and
          decoded == evidence["decoded_rgb_sha256"], "Fresh public preview differs from Phase 336")
    return dict(**process, receipt_sha256=digest(out / "receipt.json"), checkpoint_sha256=receipt["checkpoint_sha256"],
                preview_frame_sha256=receipt["frame_sha256"], png_sha256=digest(png), decoded_rgb_sha256=decoded)


def worker(args):
    fd = require_inherited_lease()
    job = json.loads(args.worker)
    check(job in jobs(STAGE), "Unexpected fresh-process worker")
    wheels = read(args.out.parent / "wheel_cache_manifest.json")
    check(wheels == read(DOC / "wheels.json") and not wheels["missing"], "Isolated wheels differ")
    try:
        result = (preview_cell(args.out.parent, job, fd) if job["mode"] == "preview"
                  else train_cell(args.out.parent, job, fd, prepared()))
    finally:
        sleep(4)
    write_report(args.out, dict(status="PASS", job=job, invariants=invariants(), runtime=metadata(),
                               dependency_inventory_sha=hash_inventory(inventory()), result=result,
                               output_checksums={k: result[k] for k in ("receipt_sha256", "stdout_sha256", "stderr_sha256")}))
    return 0


def summarize(rows, stage):
    validated = list(indexed(rows, jobs(stage)).values())
    check([r["job"]["mode"] for r in validated] == list(MODES), "Fresh-process execution order differs")
    results = {row["job"]["mode"]: row["result"] for row in validated}
    cli = {r["cli_pid"] for r in results.values()}
    wrappers = {r["worker_pid"] for r in results.values()}
    check(len(cli) == len(wrappers) == len(MODES) and not cli & wrappers and
          all(r["lease_inherited"] and r["returncode"] == 0 for r in results.values()),
          "Each admitted job must run a fresh public CLI process")
    return dict(
        exact_checkpoint=True, exact_population_edit=True, exact_float32_rgb=True, exact_png=True,
        cli_processes=len(cli), dev_reads=0, final_reads=0, rows=results,
    )


def main():
    sys.path.insert(0, str(ROOT))
    cli = parser()
    cli.add_argument("--cpu-preflight", action="store_true")
    args = cli.parse_args()
    if args.worker:
        return worker(args)
    if args.cpu_preflight:
        files = prepared()
        argv = [sys.executable, "-E", "-m", "mlx_gs.prepared_train", *train_args(*files), "--validate-only"]
        command = subprocess.run(argv, cwd=ROOT, text=True, capture_output=True, check=True, timeout=60)
        value = json.loads(command.stdout)
        check(value["status"] == "PASS" and value["identity"] == files[2]["descriptor_sha256"],
              "Fresh CPU validation differs from prepared input")
        write_report(args.out, dict(status="PASS", jobs=jobs(STAGE), validation=value))
        return 0
    check(args.resume_from is None and args.stop_after is None, "Fresh-process test requires a complete new matrix")
    with (patch.object(admission, "CEILING", GPU_CEILING),
          patch.object(training_lease, "stable_gate", shared_admission)):
        return campaign(args, STAGE, Path(__file__).name, jobs, summarize, (
            *SOURCES, CONTRACT, "freeze_phase334_kitchen_scoring.py", "run_phase181_matched_capacity.py",
            "run_phase297_replay.py", "run_phase331_kitchen_three_arm.py", "run_phase334_kitchen_final.py",
            "run_phase336_prepared_training.py", "phase291_320/phase331_kitchen_three_arm_readback.json",
            "phase291_320/phase336_prepared_training_readback.json", "phase291_320/wheels.json",
            "../../../../mlx_gs/prepared_train.py", "../../../../mlx_gs/preview_checkpoint.py",
            "../../../../mlx_gs/training/deterministic_shape.py",
        ))


if __name__ == "__main__":
    sys.exit(main())
