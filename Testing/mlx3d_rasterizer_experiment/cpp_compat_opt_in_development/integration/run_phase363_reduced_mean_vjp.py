"""Run a private, fixed-input native reduced mean pullback probe on Apple Silicon."""
import json
import os
from pathlib import Path
import sys
from time import perf_counter, sleep
from unittest.mock import patch

import numpy as np

import phase191_training_lease as training_lease
import run_phase181_matched_capacity as admission
from phase138_checkpoint import hash_inventory
from phase140_gpu_lease import require_inherited_lease
from phase147_evidence import indexed
from qualification_common import HERE, ROOT, digest, invariants, inventory, metadata, write_report
from run_phase164_dense import parser
from run_phase231_foundation import campaign
from run_phase297_replay import check, resource
from run_phase334_kitchen_final import GPU_CEILING, shared_admission

sys.path.insert(0, str(HERE / "phase291_320"))
from phase362_reduced_mean_pullback import (
    CAPTURE, FIELDS, PROJECTED, ROW, TILE, compare, eligibility, gradient_reference, push_to_world, tile_derivative,
)
from phase363_reduced_mean_metal import kernel

STAGE = "363"
CACHE_LIMIT = 6 * 2**30
LIVE_CACHE_LIMIT = 13 * 2**30
PACK_BYTES_LIMIT = 1024 * 1024
PROVENANCE = {
    "phase291_320/phase362_reduced_mean_pullback.py": "43d4701dd36a33df48e5be8183bcf3cb000f67a5b0cdcbcc15b2d198a0588bb9",
    "phase291_320/phase362_reduced_mean_pullback_readback.json": "af440fba74f76a80e2d60d49d430beebab0e989d9f73191bf62cc8eb080a2912",
}


def capture_path():
    path = Path(os.environ["PHASE363_CAPTURE"]).resolve(strict=True)
    check(path.stat().st_size < 20 * 1024**2 and digest(path) == CAPTURE, "Phase 355 native capture differs")
    return path


def jobs(stage):
    check(stage == STAGE and GPU_CEILING == 15 and all(digest(HERE / path) == expected
          for path, expected in PROVENANCE.items()), "Unexpected Phase 363 source or admission policy")
    capture_path()
    return [dict(stage=stage, kind="real", workload="reduced-mean-pullback", density="4096x256x192", block=0,
                 mode="fixed-native-projected-cotangent", seed=355, gpu_ceiling=GPU_CEILING, capture_sha256=CAPTURE)]


def pack(mean, depth, cov, scales, quats, dmean, dconic, baseline, clamped):
    n = len(depth)
    check(0 < n <= 4096, "Unexpected probe population")
    packed = np.ascontiguousarray(np.column_stack((mean, depth, cov.reshape(n, 4), scales, quats,
                                  dmean, dconic.reshape(n, 4), baseline, clamped)), dtype=np.float32)
    check(packed.shape == (n, 24) and packed.nbytes <= PACK_BYTES_LIMIT and np.isfinite(packed).all(),
          "Probe input is unbounded or nonfinite")
    return packed


def expected_mask(packed):
    return np.array([eligibility(row[3:7].reshape(2, 2), row[2], bool(row[23]))[0] for row in packed])


def capture_cases(capture):
    values = [capture[f"parameter_{name}"] for name in FIELDS]
    pose = capture["pose"]
    intrinsics = capture["intrinsics"]
    camera = np.r_[pose.ravel(), intrinsics].astype(np.float32)
    members = capture["ids"][capture["offsets"][TILE]:capture["offsets"][TILE+1]]
    position, = np.flatnonzero(members == ROW)
    native_projection = [capture[name] for name in PROJECTED]
    pure_projection = gradient_reference.project([value.astype(np.float64) for value in values],
                                                 pose.astype(np.float64), intrinsics.astype(np.float64))
    for kind in ("loss", "signed"):
        cotangent = capture[f"{kind}_cotangent"]
        native, active = tile_derivative(native_projection, members, position, cotangent)
        pure, pure_active = tile_derivative(pure_projection, members, position, cotangent)
        full, full_fd = push_to_world(values, pose.astype(float), intrinsics, native)
        pure_world, pure_fd = push_to_world(values, pose.astype(float), intrinsics, pure)
        check(full_fd["means"]["passed"] and pure_fd["means"]["passed"] and np.array_equal(active, pure_active),
              "Phase 355 independent full-product reference differs")
        for route in ("atomic", "deterministic"):
            projected = [capture[f"{route}_{kind}_projected_{name}"] for name in PROJECTED]
            baseline = capture[f"{route}_{kind}_world_means"]
            stage, convergence = push_to_world(values, pose.astype(float), intrinsics, [v[ROW] for v in projected])
            check(convergence["means"]["passed"], "Stage-local reference did not converge")
            packed = pack(capture["means"], capture["depth"], capture["covariance"], values[1], values[2], *projected[:2],
                          baseline, capture["clamped"])
            mask = expected_mask(packed)
            check(np.flatnonzero(mask).tolist() == [ROW], "Expected only the retained witness")
            yield f"{kind}_{route}", packed, camera, mask, {ROW: stage[0]}, (full[0], pure_world[0])


def control_case():
    intrinsics = np.array([170, 210, 127.5, 95.5], dtype=np.float32)
    pose = np.eye(4, dtype=np.float32)
    mean = np.array([[.03, -.08, 1.2], [.012, -.008, .015], [.18, -.14, .015], [.18, -.14, .015]], dtype=np.float32)
    scales = np.log(np.array([[.1, .15, .08], [.1, .15, .08], [.23, .0002, .002],
                              [.23, .0002, .002]], dtype=np.float32))
    q = np.array([[1, 0, 0, 0], [1, 0, 0, 0], [.95, .11, -.22, .14], [.95, .11, -.22, .14]], dtype=np.float32)
    params = [mean, scales, q, np.full((4, 1), -1, dtype=np.float32),
              np.tile(np.array([[[.1, -.2, .3]]], dtype=np.float32), (4, 1, 1))]
    mu, conic, _, _ = gradient_reference.project([value.astype(np.float64) for value in params],
                                              pose.astype(np.float64), intrinsics.astype(np.float64))
    dm = np.tile(np.array([.001, -.002], dtype=np.float32), (4, 1))
    dq = np.tile(np.array([[.9, -.4], [-.4, .2]], dtype=np.float32), (4, 1, 1))
    baseline = np.tile(np.array([.125, -0.0, -.75], dtype=np.float32), (4, 1))
    packed = pack(mu, mean[:, 2], np.linalg.inv(conic), scales, q, dm, dq, baseline, [0, 0, 0, 1])

    def objective(candidate):
        center, conic, _, _ = gradient_reference.project(candidate, pose.astype(np.float64), intrinsics.astype(np.float64))
        return float(np.sum(center * dm) + np.sum(conic * dq))

    coarse = gradient_reference.difference(objective, params, step=1e-6)[0]
    fine = gradient_reference.difference(objective, params, step=5e-7)[0]
    check(gradient_reference.compare(coarse, fine, 2e-7, 2e-4)["passed"], "Control derivative did not converge")
    mask = expected_mask(packed)
    check(mask.tolist() == [False, False, True, False], "Ordinary, near-plane or determinant-floor control differs")
    return "controls", packed, np.r_[pose.ravel(), intrinsics], mask, {2: fine[2]}, None


def diagnostic(mx, directory):
    probe = kernel(mx)
    outcomes, archive = {}, {}
    with np.load(capture_path(), allow_pickle=False) as capture:
        cases = (*capture_cases(capture), control_case())
    for label, packed, camera, mask, reference, full in cases:
        n = len(packed)
        operands = [mx.array(packed), mx.array(camera), mx.array([n], dtype=mx.uint32)]

        def run():
            tick = perf_counter()
            result, = probe(inputs=operands, output_shapes=[(n, 4)], output_dtypes=[mx.float32],
                            grid=(n, 1, 1), threadgroup=(min(n, 64), 1, 1))
            mx.eval(result)
            return np.array(result), perf_counter() - tick

        first, first_eval = run()
        times = []
        for _ in range(5):
            observed, elapsed = run()
            check(observed.tobytes() == first.tobytes(), "Repeated native output is not byte-exact")
            times.append(elapsed)
        check(first.shape == (n, 4) and first.dtype == np.float32 and np.isfinite(first).all() and
              first[:, 3].tobytes() == mask.astype(np.float32).tobytes() and
              first[~mask, :3].tobytes() == packed[~mask, 20:23].tobytes(),
              "Eligibility or unselected world-mean bytes changed")
        stage = {str(row): compare(first[row, :3], expectation) for row, expectation in reference.items()}
        check(all(outcome["passed"] for outcome in stage.values()), "Native stage-local FP64 tolerance missed")
        outcome = dict(selected=int(mask.sum()), ordinary=int((~mask).sum()), exact_repeat=True,
                       stage_local=stage, first_eval_seconds=first_eval, warm_seconds=times, input_bytes=packed.nbytes,
                       output_bytes=first.nbytes, normal_bytes_preserved=True)
        if full is not None:
            outcome.update(fixed_native_input_product=compare(first[ROW, :3], full[0]),
                           pure_fp64_product=compare(first[ROW, :3], full[1]))
        check(mx.get_active_memory() + mx.get_cache_memory() <= LIVE_CACHE_LIMIT,
              "Isolated native pullback exceeded the live/cache gate")
        outcomes[label], archive[label] = outcome, first
    path = directory / "phase363_native_outputs.npz"
    with path.open("xb") as output:
        np.savez(output, **archive)
    return dict(cases=outcomes, native_outputs_sha256=digest(path), raw_image_reads=0,
                forward_dispatches=0, optimizer_updates=0, run_scope="retained projected cotangents")


def worker(args):
    require_inherited_lease()
    job = json.loads(args.worker)
    check(job in jobs(STAGE), "Unexpected native job")
    expected = json.loads((HERE / "phase291_320/wheels.json").read_bytes())
    actual = json.loads((args.out.parent / "wheel_cache_manifest.json").read_bytes())
    check(actual == expected and not actual["missing"], "Unexpected probe dependencies")
    import mlx.core as mx

    mx.set_cache_limit(CACHE_LIMIT)
    before = resource(mx)
    try:
        with mx.stream(mx.gpu):
            result = diagnostic(mx, args.out.parent)
        result["resources"] = [before, resource(mx)]
    finally:
        sleep(4)
    write_report(args.out, dict(status="PASS", job=job, invariants=invariants(), runtime=metadata(),
                                dependency_inventory_sha=hash_inventory(inventory()), result=result,
                                output_checksums={"native_outputs": result["native_outputs_sha256"]}))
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
        with np.load(capture_path(), allow_pickle=False) as capture:
            cases = (*capture_cases(capture), control_case())
        write_report(args.out, dict(status="PASS", jobs=jobs(STAGE), cases={
            label: dict(selected=int(mask.sum()), rows=len(packed), input_bytes=packed.nbytes,
                        output_bytes=len(packed)*16, checked_reference_rows=list(reference))
            for label, packed, _, mask, reference, _ in cases
        }, raw_image_reads=0))
        return 0
    check(args.resume_from is None and args.stop_after is None, "Native probe requires one fresh worker")
    sources = (*PROVENANCE, "phase291_320/phase363_reduced_mean_metal.py",
               "phase291_320/PHASE363_NATIVE_REDUCED_MEAN_VJP_CONTRACT.md",
               "phase291_320/audit_phase355_conditioned_vjp.py",
               "phase291_320/phase355_conditioned_inputs.py",
               "phase291_320/wheels.json", "run_phase334_kitchen_final.py",
               "../../../../mlx_gs/training/gradient_reference.py")
    with (patch.object(admission, "CEILING", GPU_CEILING),
          patch.object(training_lease, "stable_gate", shared_admission)):
        return campaign(args, STAGE, Path(__file__).name, jobs, summarize, sources)


if __name__ == "__main__":
    sys.exit(main())
