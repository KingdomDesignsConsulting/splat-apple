"""Capture named native VJPs of the conditioned training row without timing."""
import json
from pathlib import Path
import sys
from time import sleep
from unittest.mock import patch

import numpy as np

import phase191_training_lease as training_lease
import run_phase181_matched_capacity as admission
import run_phase349_timing_diagnosis as timing
from phase138_checkpoint import hash_inventory
from phase140_gpu_lease import require_inherited_lease
from phase147_evidence import indexed
from qualification_common import HERE, ROOT, digest, invariants, inventory, metadata, write_report
from run_phase164_dense import parser
from run_phase231_foundation import campaign
from run_phase261_integrated import SOURCES
from run_phase297_replay import check, resource
from run_phase317_318_frozen import camera
from run_phase334_kitchen_final import GPU_CEILING, shared_admission
from phase291_320.phase355_conditioned_inputs import CASE_FILE, FIELDS, ID, ROW, TILE, VIEW, fixture


STAGE = "355"
CONTRACT = "phase291_320/PHASE355_CONDITIONED_VJP_CONTRACT.md"
P349_RUNNER = "f59dd578177455114dfcef9177b9a4ef2f0d42ddd9d844db28e96e3d3c949c79"
ATOL, RTOL = 8e-6, 3e-4
RENDER_SOURCE = (
    "core/gaussians.py",
    "preview_checkpoint.py",
    "renderer/projected_metal.py",
    "renderer/projection.py",
    "renderer/renderer.py",
    "training/adaptive_session.py",
    "training/bounded_tiles.py",
    "training/differentiable.py",
    "training/gradient_reference.py",
    "training/separable_loss.py",
)


def jobs(stage):
    check(stage == STAGE and GPU_CEILING == 15 and
          digest(HERE / "run_phase349_timing_diagnosis.py") == P349_RUNNER, "Unexpected conditioned VJP policy or source")
    spec, _, _, train, _, _ = fixture()
    return [dict(stage=stage, kind="real", workload="conditioned-vjp", density="4096x256x192", block=0,
                 mode="fixed-params-native-world-and-projected", seed=timing.frozen.SEED, gpu_ceiling=GPU_CEILING,
                 checkpoint_sha256=spec["checkpoint_sha256"], target_sha256=train["sha256"],
                 view_index=VIEW, gaussian_row=ROW, stable_id=ID)]


def snapshot(capture, prefix, fields, arrays):
    for name, value in zip(fields, arrays, strict=True):
        capture[f"{prefix}_{name}"] = np.asarray(value)


def world_vjp(mx, renderer, params, view, cotangent):
    def draw(*values):
        return renderer(dict(zip(FIELDS, values, strict=True)), view)

    (image,), gradients = mx.vjp(draw, list(params.values()), [cotangent])
    mx.eval(image, gradients)
    return image, gradients


def report_errors(capture):
    results = {}
    for field in FIELDS:
        a = capture[f"atomic_loss_world_{field}"].astype(float)
        b = capture[f"deterministic_loss_world_{field}"].astype(float)
        error = np.abs(a - b)
        failures = error > ATOL + RTOL*np.abs(b)
        results[field] = dict(failed_components=int(failures.sum()), n_components=a.size,
                              absolute_max=float(error.max()),
                              witness_failed_components=np.flatnonzero(failures[ROW]).tolist(),
                              atomic_witness=a[ROW].reshape(-1).tolist(), deterministic_witness=b[ROW].reshape(-1).tolist())
    return results


def diagnostic(mx, directory):
    from mlx_gs.preview_checkpoint import check_depth_quantization
    from mlx_gs.renderer.projected_metal import kernels
    from mlx_gs.training import bounded_tiles as atomic, deterministic_shape as deterministic
    from mlx_gs.training.differentiable import inverse, project
    from mlx_gs.training.practical_session import PracticalSession
    from mlx_gs.training.separable_loss import loss_for

    spec, saved, arrays, train, pose, intrinsics = fixture()
    view, target = camera(mx, pose, intrinsics), timing.target(mx, train)
    capture = dict(pose=np.asarray(view.W2C), intrinsics=np.array([view.fx, view.fy, view.cx, view.cy]),
                   stable_ids=arrays["ids"], parents=arrays["parents"])
    for name, cls in (("atomic", PracticalSession), ("deterministic", deterministic.DeterministicShapeSession)):
        session = cls.load(saved, spec["identity"])
        loss, image, gradients = session.step(target, view)
        mx.eval(loss, image, gradients)
        check(session.steps == 601 and session.last_edit is None, "Unexpected scheduled edit during diagnostic")
        capture[f"{name}_loss"], capture[f"{name}_image"] = np.asarray(loss), np.asarray(image)
        snapshot(capture, f"{name}_loss_world", FIELDS, (gradients[field] for field in FIELDS))
    timing.exact_arrays((capture["atomic_loss"], capture["atomic_image"]),
                        (capture["deterministic_loss"], capture["deterministic_image"]))
    params = {field: mx.array(arrays["parameter_"+field]) for field in FIELDS}
    snapshot(capture, "parameter", FIELDS, params.values())
    means, cov, radii, visible, depth, colors = project(params, view)
    check_depth_quantization(depth, visible, xp=mx)
    ids, offsets = atomic.tile_plan(means, radii, visible, depth, view.H, view.W)
    conics, opacity = inverse(cov), mx.sigmoid(params["opacities"])
    determinant = cov[:, 0, 0]*cov[:, 1, 1] - cov[:, 0, 1]*cov[:, 1, 0]
    clamped = visible & (determinant <= 1e-6)
    projection = dict(means=means, covariance=cov, radii=radii, visible=visible, depth=depth, colors=colors,
                      conics=conics, opacities=opacity, determinant=determinant, clamped=clamped, ids=ids, offsets=offsets)
    capture.update({name: np.asarray(value) for name, value in projection.items()})
    actual_tiles = np.searchsorted(capture["offsets"][1:], np.flatnonzero(capture["ids"] == ROW), side="right")
    check(actual_tiles.tolist() == [TILE], "Expected one bottom-right tile for the conditioned row")
    signed = np.zeros((view.H, view.W, 3), dtype=np.float32)
    signed[-16:, -16:] = np.random.default_rng(355).uniform(-.125, .125, (16, 16, 3)).astype(np.float32)
    cotangents = dict(loss=mx.grad(lambda rgb: loss_for(rgb, target))(mx.array(capture["atomic_image"])),
                      signed=mx.array(signed))
    for name, renderer in (("atomic", atomic.render), ("deterministic", deterministic.render)):
        image, gradients = world_vjp(mx, renderer, params, view, cotangents["signed"])
        timing.exact_arrays((image,), (capture["atomic_image"],))
        snapshot(capture, f"{name}_signed_world", FIELDS, gradients)

    bg = mx.zeros((3,), dtype=mx.float32)
    shape = mx.array([view.W, view.H, atomic.TILE_SIZE], dtype=mx.uint32)
    projected = (means, conics, opacity, colors, params["scales"], params["quaternions"])
    projected_fields = ("means", "conics", "opacities", "colors")
    for name, cotangent in cotangents.items():
        capture[f"{name}_cotangent"] = np.asarray(cotangent)
        baseline = kernels()[1](
            inputs=[means, conics, opacity, colors, ids, offsets, bg, shape, cotangent],
            output_shapes=[x.shape for x in (means, conics, opacity, colors, bg)], output_dtypes=[mx.float32]*5,
            grid=(view.W*view.H, 1, 1), threadgroup=(128, 1, 1), init_value=0,
        )
        candidate = deterministic._backward(projected, cotangent, params, view, ids, offsets, shape, clamped)
        snapshot(capture, f"atomic_{name}_projected", projected_fields, baseline[:4])
        snapshot(capture, f"deterministic_{name}_projected", projected_fields, candidate[:4])
        snapshot(capture, f"deterministic_{name}_direct", ("scales", "quaternions"), candidate[4:])
    check(all(np.isfinite(value).all() for value in capture.values()), "Nonfinite diagnostic capture")
    path = directory / "phase355_native_capture.npz"
    with path.open("xb") as record:
        np.savez(record, **capture)
    first, last = map(int, capture["offsets"][TILE:TILE+2])
    return dict(capture_sha256=digest(path), tensor_fields=len(capture), exact_image_and_loss=True,
                actual_interactions=ids.size, witness_tile=TILE, witness_tile_interactions=last-first,
                witness_float32_determinant=float(capture["determinant"][ROW]),
                witness_det_floor=bool(capture["clamped"][ROW]), det_floor_rows=int(capture["clamped"].sum()),
                witness_float32_depth=float(capture["depth"][ROW]), world_loss_comparison=report_errors(capture),
                train_reads=1, dev_reads=0, final_reads=0)


def worker(args):
    require_inherited_lease()
    job = json.loads(args.worker)
    check(job in jobs(STAGE), "Unexpected conditioned VJP worker")
    expected = json.loads((HERE / "phase291_320/wheels.json").read_bytes())
    actual = json.loads((args.out.parent / "wheel_cache_manifest.json").read_bytes())
    check(actual == expected and not actual["missing"], "Unexpected diagnostic dependencies")
    import mlx.core as mx

    mx.set_cache_limit(6 * 2**30)
    before = resource(mx)
    try:
        result = diagnostic(mx, args.out.parent)
        result["resources"] = [before, resource(mx)]
    finally:
        sleep(4)
    write_report(args.out, dict(status="PASS", job=job, invariants=invariants(), runtime=metadata(),
                                dependency_inventory_sha=hash_inventory(inventory()), result=result,
                                output_checksums={"native_capture": result["capture_sha256"]}))
    return 0


def summarize(rows, stage):
    result, = indexed(rows, jobs(stage)).values()
    return result["result"]


def main():
    sys.path.insert(0, str(ROOT))
    cli = parser()
    cli.add_argument("--cpu-preflight", action="store_true")
    args = cli.parse_args()
    if args.worker:
        return worker(args)
    if args.cpu_preflight:
        check(not args.out.exists(), "CPU preflight output exists")
        write_report(args.out, dict(status="PASS", jobs=jobs(STAGE), image_reads=0))
        return 0
    check(args.resume_from is None and args.stop_after is None, "Conditioned VJP worker must run fresh")
    with patch.object(admission, "CEILING", GPU_CEILING), patch.object(training_lease, "stable_gate", shared_admission):
        return campaign(args, STAGE, Path(__file__).name, jobs, summarize, (
            *SOURCES, CONTRACT, *timing.PINS, "run_phase349_timing_diagnosis.py", "run_phase317_318_frozen.py",
            "run_phase334_kitchen_final.py", "freeze_phase334_kitchen_scoring.py", "phase291_320/wheels.json",
            str(CASE_FILE.relative_to(HERE)), "phase291_320/phase355_conditioned_inputs.py",
            "phase291_320/audit_phase355_conditioned_vjp.py",
            *("../../../../mlx_gs/" + path for path in RENDER_SOURCE),
        ))


if __name__ == "__main__":
    sys.exit(main())
