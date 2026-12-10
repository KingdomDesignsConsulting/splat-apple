"""Qualify corrected streamed training, exact process recovery and corrected preview."""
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
from run_phase336_prepared_training import BEFORE_EDIT, EDIT, END, PREVIEW_CAMERA, SEED
from run_phase337_prepared_process_restart import MODES, child, prior, read
from run_phase343_keyfix_training import EXTRA_SOURCES

sys.path.insert(0, str(ROOT))
from mlx_gs import preview_checkpoint as preview
from mlx_gs.training import practical_checkpoint as codec
from mlx_gs.training.keyfix_identity import BACKEND, checkpoint_identity


STAGE = "345"
MODULE = "mlx_gs.prepared_train_streamed"
DESCRIPTORS = {"kitchen": "5dc50b6827fbea825dc6cff9c778f6ba7e483ca6311f6106780c66f9b3a10dcb",
               "spill": "ade3430d217bf05baed5ae882461cfe42f4cb2131fe4175a5dc20a3566f877af"}
KITCHEN = read(DOC / "phase342_streamed_benchmark_readback.json")
LEGACY = read(DOC / "phase341_streamed_fixture_readback.json")


def inputs(case):
    folder = Path(os.environ["PHASE345_FIXTURES"]).resolve(strict=True)
    path = folder / f"{case}-v3.json"
    storage = (Path(os.environ["KITCHEN_PHASE341_PREPARED"]) / "prepared" if case == "kitchen"
               else folder / "spill-storage").resolve(strict=True)
    spec = read(path)
    check(digest(path) == DESCRIPTORS[case] and digest(storage / "manifest.json") == spec["prepared_sha256"],
          "Prepared descriptor or storage identity differs")
    return path, storage, spec


def jobs(stage):
    check(stage == STAGE and GPU_CEILING == 15, "Unexpected corrected stage or resource policy")
    result = []
    for case in DESCRIPTORS:
        _, _, spec = inputs(case)
        result.extend(dict(stage=stage, kind="real" if case == "kitchen" else "synthetic",
                           workload=case, density="4096x640x480" if case == "kitchen" else "128x32x16",
                           block=index, mode=mode, seed=spec["seed"], descriptor_sha256=DESCRIPTORS[case],
                           prepared_sha256=spec["prepared_sha256"], gpu_ceiling=GPU_CEILING)
                      for index, mode in enumerate(MODES))
    return result


def endpoint_against_legacy(header, arrays):
    original = Path(os.environ["PHASE342_ENDPOINT"])
    check(digest(original) == KITCHEN["endpoint_sha256"], "Original Phase 342 endpoint differs")
    previous, tensors = codec.load(original, LEGACY["descriptor_sha256"])
    check({**previous, "identity": header["identity"]} == header and tensors.keys() == arrays.keys() and
          all(tensors[k].tobytes() == arrays[k].tobytes() for k in tensors),
          "Corrected Kitchen endpoint differs from the retained Phase 342 state")


def execute(directory, job, fd):
    case, mode = job["workload"], job["mode"]
    descriptor, storage, spec = inputs(case)
    identity = checkpoint_identity(job["descriptor_sha256"])
    name = label(job)
    out = directory / f"{name}.private"
    siblings = [j for j in jobs(STAGE) if j["workload"] == case]
    split, end, camera = (BEFORE_EDIT, END, PREVIEW_CAMERA) if case == "kitchen" else (1, 2, "train-0000")
    provenance = {k: spec[k] for k in ("protocol_sha256", "prepared_sha256")}
    raw = job["descriptor_sha256"]
    if mode == "preview":
        previous, resumed = prior(directory, siblings[2])
        run = child(directory, name, fd, "mlx_gs.preview_checkpoint", [
            "--descriptor", str(previous / "preview.json"), "--descriptor-sha256", resumed["preview_descriptor_sha256"],
            "--checkpoint", str(previous / "model.splat"), "--out", str(out)])
        rec = read(out / "receipt.json")
        check(rec["renderer"] == preview.KEYFIX_RENDERER and rec["version"] == 2 and rec["role"] == "train" and
              rec["size"] == spec["size"] and rec["camera_id"] == camera and rec["step"] == end and
              rec["checkpoint_sha256"] == resumed["checkpoint_sha256"] and rec["provenance"] == provenance and
              rec["descriptor_sha256"] == resumed["preview_descriptor_sha256"] and
              rec["frame_sha256"] == resumed["preview_frame_sha256"] and
              rec["png_sha256"] == digest(out / "preview.png"), "External corrected preview differs")
        if case == "kitchen":
            check(rec["png_sha256"] == KITCHEN["public_png_sha256"] and
                  rec["render"]["interactions"] == KITCHEN["preview_interactions"], "Kitchen preview differs from Phase 342")
        result = dict(png_sha256=rec["png_sha256"], preview_frame_sha256=rec["frame_sha256"])
    else:
        start = split if mode == "resumed" else 0
        finish = split if mode == "before-edit" else end
        argv = ["--descriptor", str(descriptor), "--descriptor-sha256", raw, "--prepared", str(storage),
                "--out", str(out), "--steps", str(finish-start), "--preview-camera", camera]
        resume_sha = None
        if mode == "resumed":
            before, earlier = prior(directory, siblings[1])
            resume_sha = earlier["checkpoint_sha256"]
            argv += ["--resume", str(before / "model.splat"), "--resume-sha256", resume_sha]
        run = child(directory, name, fd, MODULE, argv)
        rec = read(out / "receipt.json")
        header, arrays = codec.load(out / "model.splat", identity)
        frame = read(out / "preview.json")
        check(rec["version"] == 3 and rec["backend"] == BACKEND and rec["training_descriptor_sha256"] == raw and
              rec["target_validation"] == "consumed_views" and rec["training_views"] == len(spec["views"]) and
              rec["seed"] == header["runtime"]["seed"] == spec["seed"] and rec["prepared_sha256"] == spec["prepared_sha256"] and
              rec["protocol_sha256"] == spec["protocol_sha256"] and rec.get("resume_sha256") == resume_sha and
              rec["start_step"] == start and rec["step"] == header["steps"] == finish and
              rec["checkpoint_sha256"] == digest(out / "model.splat") and len(arrays) == 19 and
              header["runtime"]["sampler_order"] == spec["sampler_order"] and rec["population"] == header["population"] and
              rec["view_indices"] == spec["sampler_order"][start:finish] and math.isfinite(rec["last_loss"]) and
              0 < rec["training_seconds"] <= run["wall_seconds"] and
              rec["events"] == ([KITCHEN["population_edit"]] if case == "kitchen" and finish >= EDIT else []) and
              frame["version"] == 2 and frame["renderer"] == preview.KEYFIX_RENDERER and frame["identity"] == identity and
              frame["provenance"] == provenance and frame["checkpoint_sha256"] == rec["checkpoint_sha256"] and
              frame["camera"]["id"] == camera and rec["preview_descriptor_sha256"] == digest(out / "preview.json"),
              "Corrected training process, state, edit or preview binding differs")
        if case == "kitchen" and finish == END:
            endpoint_against_legacy(header, arrays)
        if mode == "resumed":
            _, reference = prior(directory, siblings[0])
            for key in ("checkpoint_sha256", "preview_frame_sha256", "preview_descriptor_sha256", "last_loss"):
                check(rec[key] == reference[key], f"Fresh and resumed corrected outputs differ for {key}")
        result = {k: rec[k] for k in ("last_loss", "training_seconds", "view_indices", "preview_frame_sha256",
                                      "preview_descriptor_sha256", "population", "events")}
    check(rec["status"] == "PASS" and rec["identity"] == identity and rec == read(directory / f"{name}.stdout.json"),
          "Corrected CLI receipt or identity differs")
    return dict(**run, **result, identity=identity, checkpoint_sha256=rec["checkpoint_sha256"],
                receipt_sha256=digest(out / "receipt.json"))


def worker(args):
    fd = require_inherited_lease()
    job = json.loads(args.worker)
    check(job in jobs(STAGE), "Unexpected corrected workflow job")
    wheels = read(args.out.parent / "wheel_cache_manifest.json")
    check(wheels == read(DOC / "wheels.json") and not wheels["missing"], "Isolated wheels differ")
    try:
        result = execute(args.out.parent, job, fd)
    finally:
        sleep(4)
    write_report(args.out, dict(status="PASS", job=job, invariants=invariants(), runtime=metadata(),
                               dependency_inventory_sha=hash_inventory(inventory()), result=result,
                               output_checksums={k: result[k] for k in ("receipt_sha256","stdout_sha256","stderr_sha256")}))
    return 0


def summarize(rows, stage):
    results = list(indexed(rows, jobs(stage)).values())
    children = [r["result"] for r in results]
    cli = {r["cli_pid"] for r in children}
    wrappers = {r["worker_pid"] for r in children}
    check(len(cli) == len(wrappers) == 8 and not cli & wrappers and
          all(r["lease_inherited"] and r["returncode"] == 0 for r in children), "Eight fresh leased children required")
    return dict(fresh_cli_processes=8, exact_resume_cases=list(DESCRIPTORS), p342_endpoint_fields=19,
                dev_reads=0, final_reads=0, rows=children)


def main():
    cli = parser()
    cli.add_argument("--cpu-preflight", action="store_true")
    args = cli.parse_args()
    if args.worker:
        return worker(args)
    if args.cpu_preflight:
        results = {}
        for case, raw in DESCRIPTORS.items():
            descriptor, storage, spec = inputs(case)
            command = [sys.executable, "-E", "-m", MODULE, "--descriptor", str(descriptor), "--descriptor-sha256", raw,
                       "--prepared", str(storage), "--validate-only"]
            receipt = json.loads(subprocess.run(command, cwd=ROOT, check=True, capture_output=True, timeout=60).stdout)
            check(receipt["status"] == "PASS" and receipt["identity"] == checkpoint_identity(raw) and
                  receipt["training_descriptor_sha256"] == raw and receipt["target_validation"] == "all_views" and
                  receipt["training_views"] == len(spec["views"]), "Training-only validation differs")
            results[case] = receipt
        write_report(args.out, dict(status="PASS", validation=results, jobs=jobs(STAGE)))
        return 0
    check(args.resume_from is None and args.stop_after is None, "Corrected workflow requires eight fresh children")
    sources = (*SOURCES, *EXTRA_SOURCES, "prepare_phase345_keyfix_streams.py", "run_phase336_prepared_training.py",
               "run_phase337_prepared_process_restart.py", "phase291_320/phase341_streamed_fixture_readback.json",
               "phase291_320/phase342_streamed_benchmark_readback.json", "phase291_320/PHASE345_PROCESS_CONTRACT.md",
               "../../../../mlx_gs/prepared_train.py", "../../../../mlx_gs/prepared_train_streamed.py",
               "../../../../mlx_gs/preview_checkpoint.py", "../../../../mlx_gs/training/practical_checkpoint.py")
    with (patch.object(admission, "CEILING", GPU_CEILING),
          patch.object(training_lease, "stable_gate", shared_admission)):
        return campaign(args, STAGE, Path(__file__).name, jobs, summarize, sources)


if __name__ == "__main__":
    sys.exit(main())
