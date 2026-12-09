"""Qualify the public checkpoint preview against the frozen Kitchen forward renderer."""

from contextlib import redirect_stdout
from hashlib import sha256
from io import StringIO
import json
import os
from pathlib import Path
import sys
from time import sleep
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
from run_phase317_318_frozen import camera
from run_phase331_kitchen_three_arm import inputset
from run_phase334_kitchen_final import ARMS, DOC, GPU_CEILING, P331, P331_SHA, checkpoint, shared_admission, verify_state

STAGE = "335"
SEED = 20402
CAMERA_INDEX = 90
CONTRACT = "phase291_320/PHASE335_CHECKPOINT_PREVIEW_SMOKE_CONTRACT.md"


def fixtures(stage):
    check(stage == STAGE and digest(P331) == P331_SHA, "Preview parent is not the published Phase 331 run")
    evidence = json.loads(P331.read_text())
    path = Path(os.environ["KITCHEN_PHASE331_REPORT"])
    base, protocol_path, inputs = inputset()
    check(digest(path) == evidence["report_sha256"] and digest(base / "receipt.json") == evidence["inputset_sha256"],
          "Preview parent run or prepared inputs differ")
    source = checked_report(path, 331)
    origins = group(source[0])
    bundle = base / f"seed-{SEED}"
    receipt_path = bundle / "receipt.json"
    receipt = json.loads(receipt_path.read_text())
    arrays = bundle / "initial_state.npz"
    binding = inputs["bundles"][str(SEED)]
    check(digest(receipt_path) == binding["receipt_sha256"] and digest(arrays) == binding["initial_state_sha256"],
          "Preview camera bundle differs")
    train = [r["name"] for r in json.loads(protocol_path.read_text())["views"] if r["role"] == "train"]
    check(len(train) == 255 and receipt["camera_order"][:len(train)] == train,
          "Preview camera must be in the frozen training order")
    with np.load(arrays, allow_pickle=False) as prepared:
        view = dict(id=f"train-{CAMERA_INDEX:04d}", role="train", size=[256, 192],
                    intrinsics=prepared["intrinsics"][CAMERA_INDEX].tolist(),
                    w2c=prepared["W2C"][CAMERA_INDEX].tolist())
    rows = []
    for block, arm in enumerate(ARMS):
        worker = origins[SEED, arm]
        result = worker["result"]["result"]
        row = dict(seed=SEED, mode=arm, source_phase=331, step=600, identity=result["identity"],
                   checkpoint_sha256=result["checkpoint_sha256"], state_sha256=result["step600_state_sha256"],
                   observed_seconds=result["curve"][-1]["observed_seconds"],
                   worker_sha256=worker["checkpoint"]["report_sha"])
        saved = checkpoint(row, {331: source})
        verify_state(saved, row)
        descriptor = dict(version=1, renderer="bounded-sh0-v1", checkpoint_sha256=row["checkpoint_sha256"],
                          identity=row["identity"], provenance=dict(protocol_sha256=inputs["protocol_sha256"],
                          prepared_sha256=binding["initial_state_sha256"]), camera=view)
        payload = json.dumps(descriptor, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
        job = dict(stage=stage, kind="real", workload="kitchen-preview", density="256x192", block=block, mode=arm,
                   seed=SEED, gpu_ceiling=GPU_CEILING, descriptor_sha256=sha256(payload.encode()).hexdigest(),
                   checkpoint_sha256=row["checkpoint_sha256"], worker_sha256=row["worker_sha256"])
        rows.append((job, payload, saved))
    return rows


def jobs(stage):
    return [job for job, _, _ in fixtures(stage)]


def materialize(directory, job, payload, saved):
    path = directory / f'{job["mode"]}.descriptor.json'
    with path.open("x") as file:
        file.write(payload)
    return ["--descriptor", str(path), "--descriptor-sha256", job["descriptor_sha256"], "--checkpoint", str(saved)]


def physical(mx, job, payload, saved, output):
    from PIL import Image
    from mlx_gs import preview_checkpoint as preview
    from mlx_gs.training.bounded_tiles import render
    from mlx_gs.training.practical_session import PracticalSession

    args = materialize(output.parent, job, payload, saved)
    preview_dir = output.with_suffix(".preview")
    before = resource(mx)
    check(preview.main([*args, "--out", str(preview_dir)]) == 0, "Public preview CLI failed")
    receipt = json.loads((preview_dir / "receipt.json").read_text())
    png = preview_dir / "preview.png"
    expected = json.loads(payload)
    session = PracticalSession.load(saved, expected["identity"])
    view = expected["camera"]
    rgb = render(session.params, camera(mx, np.array(view["w2c"], np.float32), view["intrinsics"]))
    mx.eval(rgb)
    rgb = np.asarray(rgb)
    check(rgb.shape == (192, 256, 3) and rgb.dtype == np.float32 and np.isfinite(rgb).all(),
          "Frozen forward frame differs in shape or dtype")
    frame_sha = sha256(rgb.tobytes(order="C")).hexdigest()
    quantized = (np.clip(rgb, 0, 1) * 255).astype(np.uint8)
    with Image.open(png) as decoded:
        check(decoded.mode == "RGB" and decoded.size == (256, 192) and
              np.array_equal(np.asarray(decoded), quantized), "Decoded PNG differs from the frozen forward image")
    match = dict(status="PASS", descriptor_sha256=job["descriptor_sha256"], checkpoint_sha256=job["checkpoint_sha256"],
                 identity=expected["identity"], renderer=expected["renderer"], camera_id=view["id"], role="train",
                 size=view["size"], step=session.steps, population=len(session.ids), frame_sha256=frame_sha,
                 png_sha256=digest(png))
    check(all(receipt[key] == value for key, value in match.items()) and match["step"] == 600 and
          0 <= receipt["render"]["interactions"] <= 2_000_000, "Public receipt differs from frozen renderer evidence")
    return dict(**match, receipt_sha256=digest(preview_dir / "receipt.json"), interactions=receipt["render"]["interactions"],
                exact_forward=True, exact_png=True, resources=[before, resource(mx)])


def worker(args):
    require_inherited_lease()
    job = json.loads(args.worker)
    rows = [row for row in fixtures(STAGE) if row[0] == job]
    check(len(rows) == 1, "Unexpected preview worker")
    wheels = json.loads((args.out.parent / "wheel_cache_manifest.json").read_text())
    check(wheels == json.loads((DOC / "wheels.json").read_text()) and not wheels["missing"], "Isolated wheels differ")
    import mlx.core as mx

    mx.set_cache_limit(6 * 2**30)
    try:
        result = physical(mx, *rows[0], args.out)
    finally:
        sleep(4)
    write_report(args.out, dict(status="PASS", job=job, invariants=invariants(), runtime=metadata(),
                                dependency_inventory_sha=hash_inventory(inventory()), result=result,
                                output_checksums={name: result[name] for name in
                                                  ("frame_sha256", "png_sha256", "receipt_sha256")}))
    return 0


def summarize(rows, stage):
    results = list(indexed(rows, jobs(stage)).values())
    check(all(row["result"]["exact_forward"] and row["result"]["exact_png"] for row in results),
          "Required preview matches missing")
    return dict(checkpoints=len(results), final_reads=0, image_reads=0,
                rows=[dict(mode=row["job"]["mode"], **{key: row["result"][key] for key in
                      ("camera_id", "role", "size", "step", "population", "exact_forward", "exact_png",
                       "frame_sha256", "png_sha256", "receipt_sha256", "interactions")}) for row in results])


def main():
    sys.path.insert(0, str(ROOT))
    cli = parser()
    cli.add_argument("--cpu-preflight", action="store_true")
    args = cli.parse_args()
    if args.worker:
        return worker(args)
    if args.cpu_preflight:
        from mlx_gs import preview_checkpoint as preview

        args.out.mkdir()
        rows = []
        for job, payload, saved in fixtures(STAGE):
            command = materialize(args.out, job, payload, saved)
            stdout = StringIO()
            with redirect_stdout(stdout):
                check(preview.main([*command, "--validate-only"]) == 0, "Preview byte-only validation failed")
            json.loads(stdout.getvalue())
            rows.append(job)
        write_report(args.out / "summary.json", dict(status="PASS", jobs=rows, final_reads=0, image_reads=0))
        return 0
    check(args.resume_from is None and args.stop_after is None, "Preview requires one fresh full matrix")
    with (patch.object(admission, "CEILING", GPU_CEILING),
          patch.object(training_lease, "stable_gate", shared_admission)):
        return campaign(args, STAGE, Path(__file__).name, jobs, summarize, (
            *SOURCES, CONTRACT, "run_phase181_matched_capacity.py", "run_phase295_control.py", "run_phase297_replay.py",
            "run_phase317_318_frozen.py", "run_phase331_kitchen_three_arm.py", "run_phase334_kitchen_final.py",
            "freeze_phase334_kitchen_scoring.py", "phase291_320/phase331_kitchen_three_arm_readback.json",
            "phase291_320/wheels.json", "../../../../mlx_gs/preview_checkpoint.py",
        ))


if __name__ == "__main__":
    sys.exit(main())
