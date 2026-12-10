"""Qualify the separately frozen portable Room workflow across public CLI processes."""
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import sys
from time import sleep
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
from run_phase336_prepared_training import BEFORE_EDIT, EDIT, END
from run_phase337_prepared_process_restart import MODES, child, prior, read
from run_phase338_prepared_resolution_capacity import check_events
from run_phase343_keyfix_training import EXTRA_SOURCES

sys.path.insert(0, str(ROOT))
from mlx_gs import preview_checkpoint as preview
from mlx_gs.training import practical_checkpoint as codec
from mlx_gs.training.keyfix_identity import BACKEND, checkpoint_identity

STAGE = "358"
CONTRACT = "phase291_320/PHASE358_PORTABLE_ROOM_CONTRACT.md"
FIXTURE = "phase291_320/phase358_room_cpu_readback.json"
FIXTURE_SHA = "1a0f9c4290270700915e756f71347e2a157efea8ff2275b7ab7aca628e30a9b1"


def inputs():
    proof = DOC / "phase358_room_cpu_readback.json"
    check(digest(proof) == FIXTURE_SHA, "Frozen Room proof differs")
    frozen = read(proof)
    root = Path(os.environ["ROOM_PHASE358_PREPARED"]).resolve(strict=True)
    packed = root / "packed"
    descriptor = packed / "descriptor.json"
    storage = packed / "prepared"
    check(digest(descriptor) == frozen["corrected_descriptor_sha256"] and
          digest(root / "protocol.json") == frozen["protocol_sha256"] and
          digest(packed / "receipt.json") == frozen["authored_receipt_sha256"] and
          digest(storage / "manifest.json") == frozen["storage_manifest_sha256"],
          "Room prepared fixture identity differs")
    spec = read(descriptor)
    check(frozen["status"] == "PASS" and frozen["cpu_validation"]["target_validation"] == "all_views" and
          frozen["original_room_quality_gate"] == "INCOMPLETE_251_OF_255" and
          frozen["omitted_train_reads"] == frozen["development_reads"] == frozen["final_reads"] == 0 and
          spec["size"] == frozen["output_size"] == [384, 256] and spec["version"] == 3 and spec["backend"] == BACKEND and
          len(spec["views"]) == frozen["registered_training_views"] == 251 and all(v["role"] == "train" for v in spec["views"]),
          "Incorrect Room workflow proof or descriptor role")
    return descriptor, storage, spec, frozen


def jobs(stage):
    check(stage == STAGE and GPU_CEILING == 15, "Unexpected Room workflow or GPU ceiling")
    _, _, spec, frozen = inputs()
    return [dict(stage=stage, kind="real", workload="portable-room", density="4096x384x256", block=block,
                 mode=mode, seed=spec["seed"], gpu_ceiling=GPU_CEILING, descriptor_sha256=frozen["corrected_descriptor_sha256"],
                 prepared_sha256=frozen["storage_manifest_sha256"]) for block, mode in enumerate(MODES)]


def train_cell(directory, name, out, job, fd, descriptor, storage, spec, camera, identity):
    mode = job["mode"]
    start, end = {"reference": (0, END), "before-edit": (0, BEFORE_EDIT), "resumed": (BEFORE_EDIT, END)}[mode]
    raw = job["descriptor_sha256"]
    argv = ["--descriptor", str(descriptor), "--descriptor-sha256", raw, "--prepared", str(storage),
            "--out", str(out), "--steps", str(end-start), "--preview-camera", camera]
    resume_sha = None
    if mode == "resumed":
        prefix, earlier = prior(directory, jobs(STAGE)[1])
        resume_sha = earlier["checkpoint_sha256"]
        argv += ["--resume", str(prefix / "model.splat"), "--resume-sha256", resume_sha]
    run = child(directory, name, fd, "mlx_gs.prepared_train_streamed", argv)
    rec = read(out / "receipt.json")
    header, arrays = codec.load(out / "model.splat", identity)
    frame = read(out / "preview.json")
    check_events(rec["events"], [EDIT] if end == END else [])
    check(rec["version"] == 3 and rec["backend"] == BACKEND and rec["training_descriptor_sha256"] == raw and
          rec["target_validation"] == "consumed_views" and rec["training_views"] == len(spec["views"]) and
          rec["prepared_sha256"] == spec["prepared_sha256"] and rec["protocol_sha256"] == spec["protocol_sha256"] and
          rec["start_step"] == start and rec["step"] == header["steps"] == end and rec.get("resume_sha256") == resume_sha and
          rec["seed"] == header["runtime"]["seed"] == spec["seed"] and rec["population"] == header["population"] and
          header["runtime"]["sampler_order"] == spec["sampler_order"] and rec["view_indices"] == spec["sampler_order"][start:end] and
          rec["edits"] == header["runtime"]["edits"] == int(end == END) and
          rec["checkpoint_sha256"] == digest(out / "model.splat") and len(arrays) == 19 and math.isfinite(rec["last_loss"]) and
          0 < rec["training_seconds"] <= run["wall_seconds"] and
          frame["version"] == 2 and frame["renderer"] == preview.KEYFIX_RENDERER and frame["identity"] == identity and
          frame["camera"]["id"] == camera and frame["camera"]["role"] == "train" and
          frame["camera"]["size"] == spec["size"] and frame["checkpoint_sha256"] == rec["checkpoint_sha256"] and
          rec["preview_descriptor_sha256"] == digest(out / "preview.json"),
          "Room corrected training checkpoint, view order, edit or preview mismatch")
    if mode == "resumed":
        full, ref = prior(directory, jobs(STAGE)[0])
        check(all(rec[key] == ref[key] for key in ("checkpoint_sha256", "preview_frame_sha256", "preview_descriptor_sha256",
                                                   "last_loss", "events")) and
              (full / "model.splat").read_bytes() == (out / "model.splat").read_bytes(),
              "Room uninterrupted and resumed results differ")
        ref_header, ref_arrays = codec.load(full / "model.splat", identity)
        check(header == ref_header and arrays.keys() == ref_arrays.keys() and
              all(tensor.tobytes() == ref_arrays[key].tobytes() for key, tensor in arrays.items()), "Room codec state differs")
    fields = ("preview_descriptor_sha256", "preview_frame_sha256", "events", "view_indices", "training_seconds", "last_loss",
              "preview_interactions", "population", "edits", "start_step", "step")
    return run, rec, dict(tensor_count=len(arrays), **{k: rec[k] for k in fields})


def preview_cell(directory, name, out, fd, spec, camera):
    from PIL import Image

    resumed, recovery = prior(directory, jobs(STAGE)[2])
    run = child(directory, name, fd, "mlx_gs.preview_checkpoint", [
        "--descriptor", str(resumed / "preview.json"), "--descriptor-sha256", recovery["preview_descriptor_sha256"],
        "--checkpoint", str(resumed / "model.splat"), "--out", str(out)])
    rec = read(out / "receipt.json")
    png = out / "preview.png"
    with Image.open(png, formats=("PNG",)) as image:
        check(image.mode == "RGB" and list(image.size) == spec["size"], "Unexpected Room preview PNG")
        decoded = sha256(image.tobytes()).hexdigest()
    check(rec["renderer"] == preview.KEYFIX_RENDERER and rec["version"] == 2 and rec["role"] == "train" and
          rec["size"] == spec["size"] and rec["camera_id"] == camera and rec["step"] == END and
          rec["provenance"] == {k: spec[k] for k in ("protocol_sha256", "prepared_sha256")} and
          rec["checkpoint_sha256"] == recovery["checkpoint_sha256"] and
          rec["descriptor_sha256"] == recovery["preview_descriptor_sha256"] and
          rec["frame_sha256"] == recovery["preview_frame_sha256"] and rec["png_sha256"] == digest(png),
          "Room external corrected preview differs")
    return run, rec, dict(png_sha256=rec["png_sha256"], decoded_rgb_sha256=decoded,
                          preview_frame_sha256=rec["frame_sha256"], render=rec["render"])


def worker(args):
    fd = require_inherited_lease()
    job = json.loads(args.worker)
    check(job in jobs(STAGE), "Unexpected Room worker")
    wheels = read(args.out.parent / "wheel_cache_manifest.json")
    check(wheels == read(DOC / "wheels.json") and not wheels["missing"], "Isolated wheels differ")
    directory = args.out.parent
    name = label(job)
    out = directory / f"{name}.private"
    descriptor, storage, spec, frozen = inputs()
    identity = checkpoint_identity(job["descriptor_sha256"])
    camera = frozen["preview_camera"]
    try:
        if job["mode"] == "preview":
            run, receipt, fields = preview_cell(directory, name, out, fd, spec, camera)
        else:
            run, receipt, fields = train_cell(directory, name, out, job, fd, descriptor, storage, spec, camera, identity)
        check(receipt["status"] == "PASS" and receipt["identity"] == identity and
              receipt == read(directory / f"{name}.stdout.json"), "Room child receipt differs")
        result = dict(**run, **fields, checkpoint_sha256=receipt["checkpoint_sha256"],
                      receipt_sha256=digest(out / "receipt.json"))
    finally:
        sleep(4)
    write_report(args.out, dict(status="PASS", job=job, invariants=invariants(), runtime=metadata(),
                               dependency_inventory_sha=hash_inventory(inventory()), result=result,
                               output_checksums={k: result[k] for k in ("receipt_sha256", "stdout_sha256", "stderr_sha256")}))
    return 0


def summarize(rows, stage):
    results = list(indexed(rows, jobs(stage)).values())
    children = [r["result"] for r in results]
    cli = {r["cli_pid"] for r in children}
    wrappers = {r["worker_pid"] for r in children}
    check(len(cli) == len(wrappers) == 4 and not cli & wrappers and
          all(r["lease_inherited"] and r["returncode"] == 0 for r in children), "Four fresh leased Room children required")
    return dict(fresh_cli_processes=4, exact_recovery=True, endpoint_fields=19, scheduled_edit=EDIT, train_views=251,
                private_fixture_sha256=FIXTURE_SHA, raw_source_image_reads=0, dev_reads=0, final_reads=0, rows=children)


def main():
    args = parser().parse_args()
    if args.worker:
        return worker(args)
    check(args.resume_from is None and args.stop_after is None, "Room comparison requires four fresh CLI processes")
    sources = (*SOURCES, *EXTRA_SOURCES, CONTRACT, FIXTURE, "prepare_phase358_room_reliability.py",
               "run_phase336_prepared_training.py", "run_phase337_prepared_process_restart.py",
               "run_phase338_prepared_resolution_capacity.py", "../../../../mlx_gs/pack_prepared_streamed.py",
               "../../../../mlx_gs/prepared_train.py", "../../../../mlx_gs/prepared_train_streamed.py",
               "../../../../mlx_gs/preview_checkpoint.py", "../../../../mlx_gs/training/practical_checkpoint.py")
    with (patch.object(admission, "CEILING", GPU_CEILING), patch.object(training_lease, "stable_gate", shared_admission)):
        return campaign(args, STAGE, Path(__file__).name, jobs, summarize, sources)


if __name__ == "__main__":
    sys.exit(main())
