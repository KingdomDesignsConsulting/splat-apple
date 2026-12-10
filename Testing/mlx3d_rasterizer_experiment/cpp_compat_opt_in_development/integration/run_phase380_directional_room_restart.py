"""Verify the directional trainer across two Room edits and a cold checkpoint."""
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

STAGE = "380"
MODULE = "mlx_gs.prepared_train_streamed"
CONTRACT = "phase291_320/PHASE380_DIRECTIONAL_ROOM_RESTART_CONTRACT.md"
PREFLIGHT = "phase291_320/phase380_directional_cpu_preflight.json"
PREFLIGHT_SHA = "23d7e157f11ec90baf74bd43f68e5bd8ce65061b859b3ce7d02dbebf7480aaf7"
OBSERVER = "phase291_320/phase380_observe_room.py"
OBSERVER_MODULE = ("Testing.mlx3d_rasterizer_experiment.cpp_compat_opt_in_development.integration."
                   "phase291_320.phase380_observe_room")
LIMIT = 241
CAMERA = "train-0138"
FIRST = 138
SCHEDULE = ((0,LIMIT),(0,239),(239,LIMIT),(LIMIT,LIMIT))
EDITS = (120,240)
V4 = "5fb3d5fe6590a05533ca34b37360b30af90a6a83ab025338a200486955348633"
STORE = "20699387ed5fa2ca9beb27ca6517847860e11409654d78a6174371f8a6b7bfbd"
FIXTURE = "phase291_320/phase380_directional_fixture_readback.json"
FIXTURE_SHA = "38325de41e2c154e3833f0aa64d4d443aa90f9fdafe09523fa9e8a8ffb823454"
PINS = {
    "mlx_gs/prepared_train.py": "512f4da49253f1892d0d52cf1f6479c65baf70887ae96823a3c990c0a0fe8bb5",
    "mlx_gs/prepared_train_streamed.py": "764740f56fa48fbcb9378bc41d7629b4896692e1968d402b097f787d628674c7",
    "mlx_gs/preview_checkpoint.py": "e1939b5c85a2cfc109d6f6670be3ab9ffaf0d96213814467947935029f6cd076",
    "mlx_gs/training/deterministic_shape_keyfix.py": "f7e5efa839d321cc8c3ae2bad39e034f1a23caf83b8a08a58e3c211920ba6e5d",
    "mlx_gs/training/deterministic_shape_directional.py": "867ba7b492ca1bc65e569dcf6983a47245bdd7fc757598f40994c6e009209ef6",
    "mlx_gs/training/directional_mean.py": "d3e443afb98b6f630ec1416ba0b8cbe95ccf67740fc0bb259c5890ae64ff817b",
    "mlx_gs/training/directional_identity.py": "5c2660802080e7bb75ba7ae27bc9baff6385010e20a160ce1f6535a1631224cb",
}


def inputs():
    folder = Path(os.environ["PHASE380_ROOM_FIXTURE"]).resolve(strict=True)
    descriptor, storage = folder/"descriptor.json", folder/"prepared"
    evidence = DOC/Path(FIXTURE).name
    check(digest(evidence)==digest(folder/"receipt.json")==FIXTURE_SHA and
          digest(descriptor)==V4 and digest(storage/"manifest.json")==STORE, "Frozen Room directional fixture differs")
    proof = read(evidence)
    spec = read(descriptor)
    check(proof["status"]=="PASS" and proof["target_validation"]=="all_views" and
          spec["size"]==[384,256] and spec["version"]==4 and spec["backend"]==BACKEND and
          spec["seed"]==38001 and spec["protocol_sha256"]==proof["protocol_sha256"]==digest(folder/"protocol.json") and
          spec["sampler_order"][0]==FIRST and sorted(spec["sampler_order"])==list(range(251)) and
          all(view["role"]=="train" for view in spec["views"]), "Fresh Room parameters or sampler differ")
    return descriptor,storage,spec


def jobs(stage):
    check(stage == STAGE and GPU_CEILING == 15 and all(digest(ROOT/path) == sha for path, sha in PINS.items()),
          "Directional full-budget source or GPU ceiling differs")
    _, _, spec = inputs()
    return [dict(stage=stage, kind="real", workload="directional-room", density="4096x384x256", block=block,
                 mode="observed-reference" if block == 0 else "preview" if start == end else f"to-{end}",
                 start=start, end=end, seed=spec["seed"], descriptor_sha256=V4, prepared_sha256=STORE,
                 gpu_ceiling=GPU_CEILING)
            for block, (start, end) in enumerate(SCHEDULE)]


def base_args(descriptor, storage):
    return ["--descriptor", str(descriptor), "--descriptor-sha256", V4, "--prepared", str(storage)]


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
        extra = dict(png_sha256=rec["png_sha256"], decoded_rgb_sha256=decoded, preview_frame_sha256=rec["frame_sha256"])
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
    active = telemetry["selected_steps"]
    check(len(cli) == len(wrappers) == 4 and not cli & wrappers and
          all(row["lease_inherited"] and row["returncode"] == 0 for row in children) and
          [event for row in literal[:-1] for event in row["events"]] == reference["events"] and
          [view for row in literal[:-1] for view in row["view_indices"]] == reference["view_indices"] and
          telemetry["active_updates"]+telemetry["ordinary_updates"] == LIMIT and
          telemetry["first_selected_rows"] == [298,2209] and len(active)>0 and
          active[0]["step"] == 1 and active[0]["view"] == FIRST and active[0]["rows"] == 2 and
          active[0]["interactions"] == 32 and
          all(reference["view_indices"][row["step"]-1] == row["view"] for row in telemetry["selected_steps"]),
          "Directional full-budget exact coverage or isolation differs")
    return dict(endpoint=LIMIT, tensor_count=19, exact_recovery=True, literal_cli_processes=3, train_updates=482,
                source_image_reads=0, dev_reads=0, final_reads=0, reference=reference, literal=literal)


def cpu_preflight(args):
    expected = jobs(STAGE)
    descriptor, storage, spec = inputs()
    argv = [sys.executable, "-E", "-m", MODULE, *base_args(descriptor, storage), "--validate-only"]
    valid = subprocess.run(argv, cwd=ROOT, capture_output=True, check=True, timeout=90)
    rec = json.loads(valid.stdout)
    check(rec["status"] == "PASS" and rec["version"] == 4 and rec["backend"] == BACKEND and
          rec["identity"] == checkpoint_identity(V4) and rec["training_descriptor_sha256"] == V4 and
          rec["target_validation"] == "all_views" and rec["training_views"] == len(spec["views"]) == 251 and
          rec["start_step"] == 0, "Directional full-budget ordinary CPU validation differs")
    write_report(args.out,dict(status="PASS",phase=STAGE,jobs=expected,validation=rec,
                               source_fixture_sha256=FIXTURE_SHA))
    return 0


def main():
    cli = parser()
    action = cli.add_mutually_exclusive_group()
    action.add_argument("--cpu-preflight", action="store_true")
    args = cli.parse_args()
    if args.worker:
        return worker(args)
    if args.cpu_preflight:
        return cpu_preflight(args)
    check(args.attest_m4 and args.resume_from is None and args.stop_after is None,
          "Directional full-budget comparison requires four fresh admitted workers")
    expected = jobs(STAGE)
    preflight_path = DOC/Path(PREFLIGHT).name
    check(digest(preflight_path) == PREFLIGHT_SHA, "Frozen CPU preflight receipt differs")
    preflight = read(preflight_path)
    check(preflight["status"] == "PASS" and preflight["phase"] == STAGE and preflight["jobs"] == expected and
          preflight["validation"]["identity"] == checkpoint_identity(V4), "Missing exact directional CPU preflight")
    sources = (*EXTRA_SOURCES, CONTRACT, PREFLIGHT, OBSERVER, FIXTURE,
               "prepare_phase380_directional_room.py", "phase291_320/phase376_count_active_updates.py",
               "run_phase337_prepared_process_restart.py",
               "../../../../mlx_gs/training/practical_checkpoint.py", *(f"../../../../{key}" for key in PINS))
    with (patch.object(admission, "CEILING", GPU_CEILING), patch.object(training_lease, "stable_gate", shared_admission)):
        return campaign(args, STAGE, Path(__file__).name, jobs, summarize, sources)


if __name__ == "__main__":
    sys.exit(main())
