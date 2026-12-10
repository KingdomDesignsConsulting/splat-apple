"""Verify the directional trainer's full budget with actual cold public resume."""
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import subprocess
import sys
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
from run_phase337_prepared_process_restart import child, prior, read
from run_phase343_keyfix_training import EXTRA_SOURCES

sys.path.insert(0, str(ROOT))
from mlx_gs import preview_checkpoint as preview
from mlx_gs.training.directional_identity import BACKEND, checkpoint_identity
from mlx_gs.training import practical_checkpoint as codec

STAGE = "376"
MODULE = "mlx_gs.prepared_train_streamed"
CONTRACT = "phase291_320/PHASE376_DIRECTIONAL_FULL_BUDGET_CONTRACT.md"
PREFLIGHT = "phase291_320/phase376_directional_cpu_preflight.json"
PREFLIGHT_SHA = "54c04256b7927ecbfaa8e6e80957d760d52b266a87d9bddd20bfbf9e503d643c"
OBSERVER = "phase291_320/phase376_count_active_updates.py"
OBSERVER_MODULE = ("Testing.mlx3d_rasterizer_experiment.cpp_compat_opt_in_development.integration."
                   "phase291_320.phase376_count_active_updates")
LIMIT = 600
CAMERA = "train-0090"
SCHEDULE = ((0, LIMIT), (0, 119), (119, 239), (239, 255), (255, 510), (510, LIMIT), (LIMIT, LIMIT))
EDITS = tuple(range(120, LIMIT+1, 120))
V3 = "5dc50b6827fbea825dc6cff9c778f6ba7e483ca6311f6106780c66f9b3a10dcb"
V4 = "64eb50a790001b7ff89a0938ddbe3540e332ec8bd60b341538b8d70c7bb30b49"
STORE = "058ee0ed729c53efb467ffa0e2eafc35dce89f208d0984edde3a9123c8718f53"
OLD_MODEL = "25ed362782bf1c4bb3a500ac5eaa519882ae5408c7f4f0ac05c137cee65521bc"
PREREQUISITES = {
    369: ("phase369-directional-restart-20261209-174604.json",
          "728a046c328921d4ebcc1eab718d43cc094ee74fe1127700f7aafcd836c612e8", 5, "exact_recovery"),
    375: ("phase375-integrated-directional-vjp-20261209-175232.json",
          "13416e25fac0d4d7f263a83978a93c9312a8a341eb9d9ff02a9d47b7d0c106fa", 2, "integrated_robustness_gate"),
}
PINS = {
    "mlx_gs/prepared_train.py": "512f4da49253f1892d0d52cf1f6479c65baf70887ae96823a3c990c0a0fe8bb5",
    "mlx_gs/prepared_train_streamed.py": "764740f56fa48fbcb9378bc41d7629b4896692e1968d402b097f787d628674c7",
    "mlx_gs/preview_checkpoint.py": "e1939b5c85a2cfc109d6f6670be3ab9ffaf0d96213814467947935029f6cd076",
    "mlx_gs/training/deterministic_shape_keyfix.py": "f7e5efa839d321cc8c3ae2bad39e034f1a23caf83b8a08a58e3c211920ba6e5d",
    "mlx_gs/training/deterministic_shape_directional.py": "867ba7b492ca1bc65e569dcf6983a47245bdd7fc757598f40994c6e009209ef6",
    "mlx_gs/training/directional_mean.py": "d3e443afb98b6f630ec1416ba0b8cbe95ccf67740fc0bb259c5890ae64ff817b",
    "mlx_gs/training/directional_identity.py": "5c2660802080e7bb75ba7ae27bc9baff6385010e20a160ce1f6535a1631224cb",
}


def input_root():
    return Path(os.environ["PHASE376_INPUT_ROOT"]).resolve(strict=True)


def descriptor_bytes(root):
    source = root / "phase345-prepared-streams/fixtures/kitchen-v3.json"
    check(digest(source) == V3, "Original corrected descriptor differs")
    spec = read(source)
    check(spec["size"] == [640, 480] and spec["seed"] == 20402 and spec["prepared_sha256"] == STORE and
          len(spec["views"]) == 255 and sorted(spec["sampler_order"]) == list(range(255)) and
          spec["views"] == [dict(id=f"train-{index:04d}", role="train") for index in range(255)],
          "Unexpected full-budget preparation metadata")
    encoded = (json.dumps(dict(spec, version=4, backend=BACKEND), sort_keys=True, separators=(",", ":"))+"\n").encode()
    check(sha256(encoded).hexdigest() == V4, "Directional descriptor bytes differ")
    return encoded


def inputs():
    root = input_root()
    descriptor = Path(os.environ["PHASE376_DESCRIPTOR"]).resolve(strict=True)
    storage = root / "phase341-streamed-kitchen-20261209-163521/prepared"
    encoded = descriptor_bytes(root)
    check(descriptor.read_bytes() == encoded and digest(storage/"manifest.json") == STORE,
          "Directional full-budget descriptor or storage differs")
    for phase, (relative, sha, workers, gate) in PREREQUISITES.items():
        source = root / relative
        check(digest(source) == sha, "Directional qualification prerequisite differs")
        result = read(source)
        check(result["phase"] == str(phase) and result["status"] == "PASS" and result["executed_verified"] == workers and
              result["matrix"][gate] is True, "Directional qualification prerequisite did not pass")
    return descriptor, storage, json.loads(encoded)


def jobs(stage):
    check(stage == STAGE and GPU_CEILING == 15 and all(digest(ROOT/path) == sha for path, sha in PINS.items()),
          "Directional full-budget source or GPU ceiling differs")
    _, _, spec = inputs()
    return [dict(stage=stage, kind="real", workload="directional-budget", density="4096x640x480", block=block,
                 mode="observed-reference" if block == 0 else "preview" if start == end else f"to-{end}",
                 start=start, end=end, seed=spec["seed"], descriptor_sha256=V4, prepared_sha256=STORE,
                 gpu_ceiling=GPU_CEILING)
            for block, (start, end) in enumerate(SCHEDULE)]


def base_args(descriptor, storage):
    return ["--descriptor", str(descriptor), "--descriptor-sha256", V4, "--prepared", str(storage)]


def cap_refusal(descriptor, storage, model, sha, directory):
    out = directory/"rejected-601"
    check(not os.path.lexists(out), "Step-cap rejection output already exists")
    argv = [sys.executable, "-E", "-m", MODULE, *base_args(descriptor, storage), "--resume", str(model),
            "--resume-sha256", sha, "--out", str(out), "--steps", "1"]
    run = subprocess.run(argv, cwd=ROOT, capture_output=True, timeout=60)
    diagnostic = "Streamed prepared training failed: Resumed run would exceed the 600-step limit"
    check(run.returncode == 1 and not run.stdout and run.stderr.decode().strip() == diagnostic and
          not os.path.lexists(out) and digest(model) == sha, "Step-cap rejection did not preserve the v4 checkpoint")
    return dict(exit_code=run.returncode, diagnostic=diagnostic, output_created=False, input_checkpoint_sha256=sha)


def read_training(out, spec, identity, start, end, resume_sha, wall):
    rec = read(out/"receipt.json")
    header, arrays = codec.load(out/"model.splat", identity)
    runtime = header["runtime"]
    order = spec["sampler_order"]
    slots = [order[i % len(order)] for i in range(start, end)]
    expected_edits = [step for step in EDITS if start < step <= end]
    frame = read(out/"preview.json")
    provenance = {key: spec[key] for key in ("protocol_sha256", "prepared_sha256")}
    check(rec["status"] == "PASS" and rec["version"] == 4 and rec["backend"] == BACKEND and
          rec["training_descriptor_sha256"] == V4 and rec["identity"] == identity and
          rec["mode"] == "training" and rec["target_validation"] == "consumed_views" and rec["training_views"] == len(order) and
          all(rec[key] == value for key, value in provenance.items()) and
          rec["seed"] == runtime["seed"] == spec["seed"] and runtime["sampler_order"] == order and
          rec.get("resume_sha256") == resume_sha and rec["start_step"] == start and rec["step"] == header["steps"] == end and
          rec["view_indices"] == slots and rec["population"] == header["population"] and
          rec["checkpoint_sha256"] == digest(out/"model.splat") and len(arrays) == 19 and
          rec["edits"] == runtime["edits"] == end//120 and [event["step"] for event in rec["events"]] == expected_edits and
          all(event["cloned"]+event["split"]+event["pruned"] > 0 and
              event["after"] == event["before"]+event["cloned"]+event["split"]-event["pruned"] for event in rec["events"]) and
          math.isfinite(rec["last_loss"]) and 0 < rec["training_seconds"] <= wall and
          frame["version"] == 2 and frame["renderer"] == preview.KEYFIX_RENDERER and frame["identity"] == identity and
          frame["provenance"] == provenance and frame["checkpoint_sha256"] == rec["checkpoint_sha256"] and
          frame["camera"]["id"] == CAMERA and frame["camera"]["role"] == "train" and frame["camera"]["size"] == spec["size"] and
          rec["preview_descriptor_sha256"] == digest(out/"preview.json"),
          "Directional full-budget training receipt/state, camera, sampler or edits differ")
    return rec, header, arrays


def execute(directory, job, fd):
    descriptor, storage, spec = inputs()
    identity = checkpoint_identity(V4)
    name = label(job)
    out = directory/f"{name}.private"
    siblings = jobs(STAGE)
    block, start, end = (job[key] for key in ("block", "start", "end"))
    if job["mode"] == "preview":
        from PIL import Image

        endpoint, resumed = prior(directory, siblings[-2])
        run = child(directory, name, fd, "mlx_gs.preview_checkpoint", [
            "--descriptor", str(endpoint/"preview.json"), "--descriptor-sha256", resumed["preview_descriptor_sha256"],
            "--checkpoint", str(endpoint/"model.splat"), "--out", str(out)])
        rec = read(out/"receipt.json")
        png = out/"preview.png"
        with Image.open(png, formats=("PNG",)) as image:
            check(image.mode == "RGB" and list(image.size) == spec["size"], "Wrong full-budget PNG raster")
            decoded = sha256(image.tobytes()).hexdigest()
        check(rec["status"] == "PASS" and rec == read(directory/f"{name}.stdout.json") and
              rec["identity"] == identity and rec["renderer"] == preview.KEYFIX_RENDERER and
              rec["version"] == 2 and rec["role"] == "train" and rec["camera_id"] == CAMERA and
              rec["size"] == spec["size"] and rec["step"] == LIMIT and
              rec["provenance"] == {key: spec[key] for key in ("protocol_sha256", "prepared_sha256")} and
              rec["checkpoint_sha256"] == resumed["checkpoint_sha256"] and
              rec["descriptor_sha256"] == resumed["preview_descriptor_sha256"] and
              rec["frame_sha256"] == resumed["preview_frame_sha256"] and
              rec["render"]["interactions"] == resumed["preview_interactions"] and rec["png_sha256"] == digest(png),
              "Directional full-budget public preview differs")
        extra = dict(png_sha256=rec["png_sha256"], decoded_rgb_sha256=decoded, preview_frame_sha256=rec["frame_sha256"],
                     cap_refusal=cap_refusal(descriptor, storage, endpoint/"model.splat", resumed["checkpoint_sha256"], directory))
    else:
        argv = [*base_args(descriptor, storage), "--preview-camera", CAMERA, "--out", str(out), "--steps", str(end-start)]
        resume_sha = None
        if start:
            parent, previous = prior(directory, siblings[block-1])
            resume_sha = previous["checkpoint_sha256"]
            argv += ["--resume", str(parent/"model.splat"), "--resume-sha256", resume_sha]
        extra = {}
        if block == 0:
            trace = directory/f"{name}.directional-telemetry.json"
            run = child(directory, name, fd, OBSERVER_MODULE, [str(trace), "--", *argv])
            extra.update(directional_telemetry=read(trace), telemetry_sha256=digest(trace))
        else:
            run = child(directory, name, fd, MODULE, argv)
        rec, header, arrays = read_training(out, spec, identity, start, end, resume_sha, run["wall_seconds"])
        check(rec == read(directory/f"{name}.stdout.json"), "Public directional CLI receipt differs")
        if start and end == LIMIT:
            full, reference = prior(directory, siblings[0])
            earlier_header, earlier_arrays = codec.load(full/"model.splat", identity)
            check((full/"model.splat").read_bytes() == (out/"model.splat").read_bytes() and header == earlier_header and
                  arrays.keys() == earlier_arrays.keys() and all(a.tobytes() == earlier_arrays[k].tobytes()
                  for k, a in arrays.items()) and all(rec[key] == reference[key] for key in (
                      "checkpoint_sha256", "preview_descriptor_sha256", "preview_frame_sha256", "last_loss")),
                  "Directional full-budget resumed model differs from uninterrupted")
        extra.update({key: rec[key] for key in ("start_step", "step", "events", "view_indices", "last_loss", "population",
                     "training_seconds", "preview_descriptor_sha256", "preview_frame_sha256", "preview_interactions")})
        extra["next_id"] = header["runtime"]["next_id"]
    check(require_inherited_lease() == fd, "Directional full-budget worker lease changed")
    return dict(**run, **extra, identity=identity, checkpoint_sha256=rec["checkpoint_sha256"],
                receipt_sha256=digest(out/"receipt.json"))


def worker(args):
    fd = require_inherited_lease()
    job = json.loads(args.worker)
    check(job in jobs(STAGE), "Unexpected directional full-budget worker")
    wheels = read(args.out.parent/"wheel_cache_manifest.json")
    check(wheels == read(DOC/"wheels.json") and not wheels["missing"], "Isolated wheels differ")
    try:
        result = execute(args.out.parent, job, fd)
    finally:
        sleep(4)
    checksums = {key: result[key] for key in ("receipt_sha256", "telemetry_sha256", "stdout_sha256", "stderr_sha256") if key in result}
    write_report(args.out, dict(status="PASS", job=job, invariants=invariants(), runtime=metadata(),
                               dependency_inventory_sha=hash_inventory(inventory()), result=result, output_checksums=checksums))
    return 0


def summarize(rows, stage):
    expected = jobs(stage)
    mapped = indexed(rows, expected)
    reference, *literal = [mapped[job_identity(job)]["result"] for job in expected]
    children = [reference, *literal]
    cli = {row["cli_pid"] for row in children}
    wrappers = {row["worker_pid"] for row in children}
    telemetry = reference["directional_telemetry"]
    check(len(cli) == len(wrappers) == 7 and not cli & wrappers and
          all(row["lease_inherited"] and row["returncode"] == 0 for row in children) and
          [event for row in literal[:-1] for event in row["events"]] == reference["events"] and
          [view for row in literal[:-1] for view in row["view_indices"]] == reference["view_indices"] and
          telemetry["active_updates"]+telemetry["ordinary_updates"] == LIMIT and
          all(reference["view_indices"][row["step"]-1] == row["view"] for row in telemetry["selected_steps"]),
          "Directional full-budget exact coverage or isolation differs")
    return dict(endpoint=LIMIT, tensor_count=19, exact_recovery=True, literal_cli_processes=6, train_updates=1200,
                actual_wraps=[256, 511], source_image_reads=0, dev_reads=0, final_reads=0,
                reference=reference, literal=literal)


def cpu_preflight(args):
    expected = jobs(STAGE)
    descriptor, storage, spec = inputs()
    argv = [sys.executable, "-E", "-m", MODULE, *base_args(descriptor, storage), "--validate-only"]
    valid = subprocess.run(argv, cwd=ROOT, capture_output=True, check=True, timeout=90)
    rec = json.loads(valid.stdout)
    check(rec["status"] == "PASS" and rec["version"] == 4 and rec["backend"] == BACKEND and
          rec["identity"] == checkpoint_identity(V4) and rec["training_descriptor_sha256"] == V4 and
          rec["target_validation"] == "all_views" and rec["training_views"] == len(spec["views"]) == 255 and
          rec["start_step"] == 0, "Directional full-budget ordinary CPU validation differs")
    old = input_root()/"phase345-corrected-streams-20261209-165311_artifacts/real_kitchen_4096x640x480_2_resumed.private/model.splat"
    check(digest(old) == OLD_MODEL, "Reference v3 checkpoint differs")
    refused = subprocess.run([*argv, "--resume", str(old), "--resume-sha256", OLD_MODEL],
                             cwd=ROOT, capture_output=True, timeout=60)
    message = refused.stderr.decode().strip()
    check(refused.returncode == 1 and not refused.stdout and "identity" in message.lower() and digest(old) == OLD_MODEL,
          "Version-4 full-budget identity accepted the authenticated v3 checkpoint")
    write_report(args.out, dict(status="PASS", phase=STAGE, jobs=expected, validation=rec,
                                incompatible_v3=dict(rejected=True, checkpoint_sha256=OLD_MODEL, diagnostic=message)))
    return 0


def main():
    cli = parser()
    action = cli.add_mutually_exclusive_group()
    action.add_argument("--cpu-preflight", action="store_true")
    action.add_argument("--prepare-descriptor", action="store_true")
    args = cli.parse_args()
    if args.worker:
        return worker(args)
    if args.prepare_descriptor:
        with args.out.open("xb") as fd:
            fd.write(descriptor_bytes(input_root()))
        return 0
    if args.cpu_preflight:
        return cpu_preflight(args)
    check(args.attest_m4 and args.resume_from is None and args.stop_after is None,
          "Directional full-budget comparison requires seven fresh admitted workers")
    expected = jobs(STAGE)
    preflight_path = DOC/Path(PREFLIGHT).name
    check(digest(preflight_path) == PREFLIGHT_SHA, "Frozen CPU preflight receipt differs")
    preflight = read(preflight_path)
    check(preflight["status"] == "PASS" and preflight["phase"] == STAGE and preflight["jobs"] == expected and
          preflight["validation"]["identity"] == checkpoint_identity(V4), "Missing exact directional CPU preflight")
    sources = (*EXTRA_SOURCES, CONTRACT, PREFLIGHT, OBSERVER, "run_phase337_prepared_process_restart.py",
               "../../../../mlx_gs/training/practical_checkpoint.py", *(f"../../../../{key}" for key in PINS))
    with (patch.object(admission, "CEILING", GPU_CEILING), patch.object(training_lease, "stable_gate", shared_admission)):
        return campaign(args, STAGE, Path(__file__).name, jobs, summarize, sources)


if __name__ == "__main__":
    sys.exit(main())
