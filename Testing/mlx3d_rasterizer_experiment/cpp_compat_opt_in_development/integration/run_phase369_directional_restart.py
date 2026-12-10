"""Qualify the experimental directional route and its literal cross-process recovery."""
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import sys
from time import sleep, perf_counter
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
from mlx_gs.training.directional_identity import BACKEND, checkpoint_identity

STAGE = "369"
VERSION = 4
CONTRACT = "phase291_320/PHASE369_DIRECTIONAL_RESTART_CONTRACT.md"
FIXTURE = "phase291_320/phase369_directional_fixture_readback.json"
FIXTURE_SHA = "3189d6d4c4afb2a6bebe3c3a466ad858978af29a0eeb114a70e5f68071e957d2"


def inputs():
    proof = DOC / "phase369_directional_fixture_readback.json"
    check(digest(proof) == FIXTURE_SHA, "Frozen two-view directional preparation proof differs")
    frozen = read(proof)
    root = Path(os.environ["KITCHEN_PHASE369_PREPARED"]).resolve(strict=True)
    packed = root / "packed"
    descriptor = packed / "descriptor.json"
    storage = packed / "prepared"
    check(digest(descriptor) == frozen["descriptor_sha256"] and digest(root / "protocol.json") == frozen["protocol_sha256"] and
          digest(packed / "receipt.json") == frozen["pack_receipt_sha256"] and
          digest(storage / "manifest.json") == frozen["prepared_sha256"], "Directional prepared fixture differs")
    spec = read(descriptor)
    check(frozen["status"] == "PASS" and frozen["source_v3_checkpoint_rejected"] and
          frozen["ordinary_cpu_validation"]["target_validation"] == "all_views" and
          spec["size"] == [640,480] and spec["version"] == VERSION and spec["backend"] == BACKEND and spec["sampler_order"] == [0,1] and
          spec["views"] == [dict(id="train-0049",role="train"),dict(id="train-0000",role="train")], "Prepared view plan differs")
    return descriptor, storage, spec, frozen


def jobs(stage):
    check(stage == STAGE and GPU_CEILING == 15, "Unexpected directional stage or GPU ceiling")
    _,_,spec,frozen = inputs()
    return [dict(stage=stage,kind="real",workload="directional-kitchen",density="4096x640x480",block=block,
                 mode=mode,seed=spec["seed"],gpu_ceiling=GPU_CEILING,descriptor_sha256=frozen["descriptor_sha256"],
                 prepared_sha256=frozen["prepared_sha256"]) for block,mode in enumerate(("active-proof",*MODES))]


def by_mode(stage, mode):
    return next(job for job in jobs(stage) if job["mode"] == mode)


def exposure(spec, start, end):
    order = spec["sampler_order"]
    return [order[i%len(order)] for i in range(start,end)]


def read_training(out, rec, spec, identity, raw, start, end, resume_sha, camera):
    header, arrays = codec.load(out/"model.splat",identity)
    frame = read(out/"preview.json")
    events = rec["events"]
    check_events(events,[EDIT] if end == END else [])
    check(rec["version"] == VERSION and rec["backend"] == BACKEND and rec["training_descriptor_sha256"] == raw and
          rec["target_validation"] == "consumed_views" and rec["training_views"] == 2 and
          rec["prepared_sha256"] == spec["prepared_sha256"] and rec["protocol_sha256"] == spec["protocol_sha256"] and
          rec["start_step"] == start and rec["step"] == header["steps"] == end and rec.get("resume_sha256") == resume_sha and
          rec["seed"] == header["runtime"]["seed"] == spec["seed"] and rec["population"] == header["population"] and
          header["runtime"]["sampler_order"] == spec["sampler_order"] and rec["view_indices"] == exposure(spec,start,end) and
          rec["edits"] == header["runtime"]["edits"] == len(events) and rec["checkpoint_sha256"] == digest(out/"model.splat") and
          len(arrays) == 19 and math.isfinite(rec["last_loss"]) and frame["version"] == 2 and
          frame["renderer"] == preview.KEYFIX_RENDERER and frame["identity"] == identity and frame["camera"]["id"] == camera and
          frame["camera"]["role"] == "train" and frame["camera"]["size"] == spec["size"] and
          frame["checkpoint_sha256"] == rec["checkpoint_sha256"] and rec["preview_descriptor_sha256"] == digest(out/"preview.json"),
          "Directional checkpoint, optimizer, exposure, edit or preview differs")
    return header,arrays


def literal_train(directory,name,out,job,fd,descriptor,storage,spec,camera,identity):
    mode = job["mode"]
    start,end = {"reference":(0,END),"before-edit":(0,BEFORE_EDIT),"resumed":(BEFORE_EDIT,END)}[mode]
    raw = job["descriptor_sha256"]
    argv = ["--descriptor",str(descriptor),"--descriptor-sha256",raw,"--prepared",str(storage),
            "--out",str(out),"--steps",str(end-start),"--preview-camera",camera]
    resume_sha = None
    if mode == "resumed":
        prefix,previous = prior(directory,by_mode(STAGE,"before-edit"))
        resume_sha = previous["checkpoint_sha256"]
        argv += ["--resume",str(prefix/"model.splat"),"--resume-sha256",resume_sha]
    if mode == "reference":
        active_job = by_mode(STAGE,"active-proof")
        _, active = prior(directory,active_job)
        activation_path = directory/(label(active_job)+".active-proof.json")
        check(digest(activation_path) == active["active_evidence_sha256"] and
              read(activation_path) == active["active_evidence"] and active["active_evidence"]["selected_rows"] == [713],
              "Literal training requested before verified native directional activation proof")
    run = child(directory,name,fd,"mlx_gs.prepared_train_streamed",argv)
    rec = read(out/"receipt.json")
    header,arrays = read_training(out,rec,spec,identity,raw,start,end,resume_sha,camera)
    check(0 < rec["training_seconds"] <= run["wall_seconds"],"Unbounded native directional timing")
    if mode == "resumed":
        full,ref = prior(directory,by_mode(STAGE,"reference"))
        ref_header,ref_arrays = codec.load(full/"model.splat",identity)
        check(all(rec[key] == ref[key] for key in ("checkpoint_sha256","preview_frame_sha256","preview_descriptor_sha256",
                                                   "last_loss","events")) and
              (full/"model.splat").read_bytes() == (out/"model.splat").read_bytes() and header==ref_header and
              arrays.keys()==ref_arrays.keys() and all(value.tobytes()==ref_arrays[key].tobytes() for key,value in arrays.items()),
              "Uninterrupted and resumed directional states differ")
    fields = ("preview_descriptor_sha256","preview_frame_sha256","events","view_indices","training_seconds","last_loss",
              "preview_interactions","population","edits","start_step","step")
    return run,rec,dict(tensor_count=len(arrays),**{k:rec[k] for k in fields})


def literal_preview(directory,name,out,fd,spec,camera):
    from PIL import Image

    resumed,recovery = prior(directory,by_mode(STAGE,"resumed"))
    run = child(directory,name,fd,"mlx_gs.preview_checkpoint",[
        "--descriptor",str(resumed/"preview.json"),"--descriptor-sha256",recovery["preview_descriptor_sha256"],
        "--checkpoint",str(resumed/"model.splat"),"--out",str(out)])
    rec = read(out/"receipt.json")
    png = out/"preview.png"
    with Image.open(png,formats=("PNG",)) as image:
        check(image.mode == "RGB" and list(image.size) == spec["size"],"Unexpected directional preview PNG")
        decoded = sha256(image.tobytes()).hexdigest()
    check(rec["renderer"] == preview.KEYFIX_RENDERER and rec["version"] == 2 and rec["role"] == "train" and
          rec["size"] == spec["size"] and rec["camera_id"] == camera and rec["step"] == END and
          rec["provenance"] == {k:spec[k] for k in ("protocol_sha256","prepared_sha256")} and
          rec["checkpoint_sha256"] == recovery["checkpoint_sha256"] and
          rec["descriptor_sha256"] == recovery["preview_descriptor_sha256"] and
          rec["frame_sha256"] == recovery["preview_frame_sha256"] and rec["png_sha256"] == digest(png),
          "Directional external corrected preview differs")
    return run,rec,dict(png_sha256=rec["png_sha256"],decoded_rgb_sha256=decoded,
                        preview_frame_sha256=rec["frame_sha256"],render=rec["render"])


def active(directory,name,out,descriptor,storage,spec,frozen,camera,identity):
    from phase291_320.phase369_probe_active_update import first_step

    raw = frozen["descriptor_sha256"]
    expected = frozen["source_proof"]
    tick = perf_counter()
    observed = first_step(descriptor,raw,storage,out,spec=spec,expected_row=expected["initial_conditioned"]["array_row"],
                          expected_camera=camera,expected_parameters=expected["initial_parameter_sha256"])
    wall = perf_counter()-tick
    rec = read(out/"receipt.json")
    runtime,arrays = read_training(out,rec,spec,identity,raw,0,1,None,camera)
    check(runtime["runtime"]["next_id"] == 4096 and observed["candidate_rejected_by_v3"] and
          sha256(arrays["parameter_means"][713].tobytes()).hexdigest() == observed["applied_selected_row_bits_sha256"] and
          sha256(arrays["m_means"][713].tobytes()).hexdigest() == observed["selected_mean_moment_sha256"],
          "Published first-step checkpoint does not retain the selected Adam update")
    observed["preview_frame_sha256"] = rec["preview_frame_sha256"]
    proof = directory/(name+".active-proof.json")
    write_report(proof,observed)
    return dict(wall_seconds=wall,worker_pid=os.getpid(),lease_inherited=True,returncode=0),rec,dict(
        active_evidence=observed,active_evidence_sha256=digest(proof),step=rec["step"],view_indices=rec["view_indices"],
        preview_descriptor_sha256=rec["preview_descriptor_sha256"],preview_frame_sha256=rec["preview_frame_sha256"])


def worker(args):
    fd = require_inherited_lease()
    job = json.loads(args.worker)
    check(job in jobs(STAGE),"Unexpected directional worker")
    wheels = read(args.out.parent/"wheel_cache_manifest.json")
    check(wheels == read(DOC/"wheels.json") and not wheels["missing"],"Isolated wheels differ")
    directory = args.out.parent
    name = label(job)
    out = directory/f"{name}.private"
    descriptor,storage,spec,frozen = inputs()
    identity = checkpoint_identity(job["descriptor_sha256"])
    camera = spec["views"][0]["id"]
    try:
        if job["mode"] == "active-proof":
            run,receipt,fields = active(directory,name,out,descriptor,storage,spec,frozen,camera,identity)
        elif job["mode"] == "preview":
            run,receipt,fields = literal_preview(directory,name,out,fd,spec,camera)
        else:
            run,receipt,fields = literal_train(directory,name,out,job,fd,descriptor,storage,spec,camera,identity)
        outputs = {"receipt_sha256":digest(out/"receipt.json")}
        if job["mode"] != "active-proof":
            check(receipt == read(directory/f"{name}.stdout.json"),"Directional child receipt differs")
            outputs.update({k:run[k] for k in ("stdout_sha256","stderr_sha256")})
        else:
            outputs["active_evidence_sha256"] = fields["active_evidence_sha256"]
        check(receipt["status"] == "PASS" and receipt["identity"] == identity and require_inherited_lease() == fd,
              "Directional worker identity or parent lease differs")
        result = {**run,**fields,**outputs,"checkpoint_sha256":receipt["checkpoint_sha256"]}
    finally:
        sleep(4)
    write_report(args.out,dict(status="PASS",job=job,invariants=invariants(),runtime=metadata(),
                               dependency_inventory_sha=hash_inventory(inventory()),result=result,output_checksums=outputs))
    return 0


def summarize(rows,stage):
    results = list(indexed(rows,jobs(stage)).values())
    activation = results[0]["result"]
    children = [row["result"] for row in results[1:]]
    cli = {r["cli_pid"] for r in children}
    wrappers = {r["worker_pid"] for r in children}
    check(len(cli) == len(wrappers) == 4 and not cli & wrappers and activation["worker_pid"] not in cli|wrappers and
          all(r["lease_inherited"] and r["returncode"] == 0 for r in children+[activation]) and
          activation["active_evidence"]["selected_rows"] == [713],
          "Directional qualification requires isolated activation and four fresh leased children")
    return dict(active_update=activation,fresh_cli_processes=4,exact_recovery=True,endpoint_fields=19,scheduled_edit=EDIT,
                source_fixture_report_sha256=FIXTURE_SHA,source_image_reads=0,dev_reads=0,final_reads=0,rows=children)


def main():
    args = parser().parse_args()
    if args.worker:
        return worker(args)
    check(args.resume_from is None and args.stop_after is None,"Directional comparison requires a fresh five-worker campaign")
    sources = (*SOURCES,*EXTRA_SOURCES,CONTRACT,FIXTURE,"phase291_320/phase369_probe_active_update.py",
               "phase291_320/phase364_conditioning_readback.json","prepare_phase369_directional_kitchen.py",
               "run_phase336_prepared_training.py","run_phase337_prepared_process_restart.py","run_phase338_prepared_resolution_capacity.py",
               "../../../../mlx_gs/pack_prepared_streamed.py","../../../../mlx_gs/prepared_train.py",
               "../../../../mlx_gs/prepared_train_streamed.py","../../../../mlx_gs/preview_checkpoint.py",
               "../../../../mlx_gs/training/practical_checkpoint.py","../../../../mlx_gs/training/directional_identity.py",
               "../../../../mlx_gs/training/deterministic_shape_directional.py","../../../../mlx_gs/training/directional_mean.py")
    with (patch.object(admission,"CEILING",GPU_CEILING),patch.object(training_lease,"stable_gate",shared_admission)):
        return campaign(args,STAGE,Path(__file__).name,jobs,summarize,sources)


if __name__ == "__main__":
    sys.exit(main())
