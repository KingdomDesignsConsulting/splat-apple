"""Verify public v1 rejection and v2 correction at the bounded depth-key edge."""

from contextlib import redirect_stderr, redirect_stdout
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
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
from run_phase164_dense import parser
from run_phase231_foundation import campaign
from run_phase261_integrated import SOURCES
from run_phase297_replay import check, resource
from run_phase334_kitchen_final import DOC, GPU_CEILING, shared_admission

STAGE = "340"
CONTRACT = "phase291_320/PHASE340_CORRECTED_PREVIEW_CONTRACT.md"
ATOL = 2e-6
SHAPE = (16, 32, 3)
SIDES = [32, 16]


def jobs(stage):
    check(stage == STAGE, "Unexpected corrected preview stage")
    return [dict(stage=stage, kind="contracts", workload="depth-key-preview", density="2x32x16", block=0,
                 mode="versioned", seed=34001, gpu_ceiling=GPU_CEILING)]


def args_for(model, fixture):
    path, sha = fixture
    return ["--descriptor", str(path), "--descriptor-sha256", sha, "--checkpoint", str(model)]


def fixtures(directory):
    from mlx_gs import preview_checkpoint as preview
    from phase291_320.phase340_preview_fixture import expected_frame, make_fixture

    items = {}
    for label, spill in (("ordinary", False), ("spill", True)):
        model, descriptors = make_fixture(directory / label, spill=spill)
        spec, header, params = preview.load_preview(*descriptors[2], model)
        reference = expected_frame(params, spec["camera"])
        check(reference.shape == SHAPE and np.isfinite(reference).all() and header["population"] == 2 and
              abs(float(reference[8, 8, 1])-.39346934) < ATOL and
              abs(float(reference[8, 24, 0])-.39346934) < ATOL,
              "Independent ordered reference frame differs")
        items[label] = model, descriptors, reference
    return items


def render_case(preview, model, choice, reference, out, version):
    from PIL import Image

    stdout, stderr = StringIO(), StringIO()
    with redirect_stdout(stdout), redirect_stderr(stderr):
        code = preview.main([*args_for(model, choice), "--out", str(out)])
    if code != 0:
        raise ValueError(f"Corrected preview experiment failed for descriptor v{version}: {stderr.getvalue()}")
    check(not stderr.getvalue(), "Preview success has unexpected stderr")
    record = out / "receipt.json"
    receipt = json.loads(record.read_text())
    check(receipt == json.loads(stdout.getvalue()), "CLI JSON differs from the public receipt")
    spec, header, params = preview.load_preview(*choice, model)
    model_sha = digest(model)
    check(receipt["status"] == "PASS" and receipt["version"] == spec["version"] == version and
          receipt["checkpoint_sha256"] == model_sha == spec["checkpoint_sha256"] and
          receipt["descriptor_sha256"] == choice[1] and receipt["renderer"] == spec["renderer"] and
          receipt["identity"] == header["identity"] == spec["identity"] and
          receipt["provenance"] == spec["provenance"] and receipt["camera_id"] == spec["camera"]["id"] and
          receipt["role"] == "train" and receipt["step"] == 1 and receipt["population"] == 2 and
          receipt["size"] == SIDES and receipt["render"]["interactions"] == 2,
          "Rendered receipt is not bound to its exact state and camera")
    raw, diagnostics = preview.render_frame(spec, params)
    check(raw.shape == SHAPE and raw.dtype == np.float32 and np.isfinite(raw).all() and
          diagnostics["interactions"] == 2, "Native depth-key frame or interaction count differs")
    error = float(np.max(np.abs(raw.astype(np.float64) - reference)))
    frame_sha = sha256(raw.tobytes(order="C")).hexdigest()
    png = out / "preview.png"
    png_sha = digest(png)
    with Image.open(png) as image:
        check(image.mode == "RGB" and list(image.size) == SIDES, "Preview pixel format or dimensions differ")
        decoded = np.array(image)
    expected = (np.clip(raw, 0, 1) * 255).astype(np.uint8)
    check(error <= ATOL and np.array_equal(decoded, expected) and
          receipt["frame_sha256"] == frame_sha and receipt["png_sha256"] == png_sha and
          min(float(raw[8, 8, 1]), float(raw[8, 24, 0])) > .39,
          "Rendered preview differs from the ordered oracle, public PNG or receipt")
    return dict(version=version, renderer=spec["renderer"], checkpoint_sha256=model_sha,
                descriptor_sha256=choice[1], receipt_sha256=digest(record), frame_sha256=frame_sha,
                png_sha256=png_sha, decoded_sha256=sha256(decoded.tobytes()).hexdigest(), oracle_max_abs=error,
                green_center=float(raw[8, 8, 1]), red_center=float(raw[8, 24, 0]),
                interactions=diagnostics["interactions"], diagnostics=receipt["render"])


def physical(mx, directory):
    from mlx_gs import preview_checkpoint as preview

    directory.mkdir()
    cases = fixtures(directory)
    resources = [resource(mx)]
    model, choices, reference = cases["ordinary"]
    ordinary = {str(v): render_case(preview, model, choices[v], reference, directory / f"ordinary-v{v}", v)
                for v in (1, 2)}
    a, b = ordinary.values()
    check(a["descriptor_sha256"] != b["descriptor_sha256"] and all(
        a[key] == b[key] for key in ("checkpoint_sha256", "frame_sha256", "png_sha256", "decoded_sha256")),
        "Nonspill legacy and corrected renders differ")
    resources.append(resource(mx))

    model, choices, reference = cases["spill"]
    legacy_out = directory / "spill-v1-rejected"
    stdout, stderr = StringIO(), StringIO()
    with redirect_stdout(stdout), redirect_stderr(stderr):
        rejected = preview.main([*args_for(model, choices[1]), "--out", str(legacy_out)])
    message = stderr.getvalue().strip()
    check(rejected == 1 and not stdout.getvalue() and not legacy_out.exists() and
          "Legacy packed depth key exceeds its preview bounds" in message,
          "Legacy spill must fail at the packed-depth guard before publishing")
    corrected = render_case(preview, model, choices[2], reference, directory / "spill-v2-corrected", 2)
    check(corrected["checkpoint_sha256"] == digest(model) and corrected["descriptor_sha256"] != choices[1][1],
          "Corrected spill preview is unpaired")
    resources.append(resource(mx))
    return dict(
        ordinary=ordinary, spill_corrected=corrected, legacy_spill=dict(returncode=rejected,
        error=message, output_created=False, descriptor_sha256=choices[1][1], checkpoint_sha256=digest(model)),
        ordinary_exact_v1_v2=True, corrected_matches_oracle=True, oracle_tolerance=ATOL,
        dataset_reads=0, resources=resources,
    )


def worker(args):
    require_inherited_lease()
    job = json.loads(args.worker)
    check(job in jobs(STAGE), "Unexpected corrected preview worker")
    wheels = json.loads((args.out.parent / "wheel_cache_manifest.json").read_text())
    check(wheels == json.loads((DOC / "wheels.json").read_text()) and not wheels["missing"], "Isolated wheels differ")
    import mlx.core as mx

    mx.set_cache_limit(6 * 2**30)
    try:
        result = physical(mx, args.out.with_suffix(".private"))
    finally:
        sleep(4)
    output = {f"ordinary_v{version}": row["receipt_sha256"] for version, row in result["ordinary"].items()}
    output["spill_corrected"] = result["spill_corrected"]["receipt_sha256"]
    write_report(args.out, dict(status="PASS", job=job, invariants=invariants(), runtime=metadata(),
                               dependency_inventory_sha=hash_inventory(inventory()), result=result,
                               output_checksums=output))
    return 0


def summarize(rows, stage):
    row, = indexed(rows, jobs(stage)).values()
    return row["result"]


def main():
    sys.path.insert(0, str(ROOT))
    cli = parser()
    cli.add_argument("--cpu-preflight", action="store_true")
    args = cli.parse_args()
    if args.worker:
        return worker(args)
    if args.cpu_preflight:
        from mlx_gs import preview_checkpoint as preview

        fixtures_dir = args.out.with_suffix(".fixtures")
        fixtures_dir.mkdir()
        checked = {}
        for name, case in fixtures(fixtures_dir).items():
            model, choices, reference = case
            summaries = []
            for version in (1, 2):
                output = StringIO()
                with redirect_stdout(output):
                    code = preview.main([*args_for(model, choices[version]), "--validate-only"])
                meta = json.loads(output.getvalue())
                check(code == 0 and meta["status"] == "PASS" and meta["version"] == version and
                      meta["mode"] == "validation" and meta["checkpoint_sha256"] == digest(model),
                      "CPU preview descriptor validation differs")
                summaries.append(meta)
            checked[name] = dict(validated=summaries, oracle_green=float(reference[8, 8, 1]),
                                 oracle_red=float(reference[8, 24, 0]))
        write_report(args.out, dict(status="PASS", phase=340, dataset_reads=0, job=jobs(STAGE)[0], fixtures=checked))
        return 0
    check(args.resume_from is None and args.stop_after is None, "Corrected preview requires a fresh worker")
    with (patch.object(admission, "CEILING", GPU_CEILING),
          patch.object(training_lease, "stable_gate", shared_admission)):
        return campaign(args, STAGE, Path(__file__).name, jobs, summarize, (
            *SOURCES, CONTRACT, "run_phase181_matched_capacity.py", "run_phase297_replay.py",
            "run_phase334_kitchen_final.py", "phase291_320/wheels.json", "phase291_320/phase340_preview_fixture.py",
            "../../../../mlx_gs/preview_checkpoint.py", "../../../../mlx_gs/training/bounded_tiles_keyfix.py",
            "../../../../mlx_gs/training/gradient_reference.py",
        ))


if __name__ == "__main__":
    sys.exit(main())
