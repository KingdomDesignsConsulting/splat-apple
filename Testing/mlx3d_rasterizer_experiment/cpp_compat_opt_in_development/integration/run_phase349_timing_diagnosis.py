"""Diagnose the atomic and deterministic SH0 routes from an identical retained state."""

from collections import defaultdict
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
from statistics import median
import sys
from time import perf_counter, sleep
from unittest.mock import patch

import numpy as np

import audit_phase349_timing_inputs as frozen
import phase191_training_lease as training_lease
import run_phase181_matched_capacity as admission
from phase138_checkpoint import hash_inventory
from phase140_gpu_lease import require_inherited_lease
from phase147_evidence import indexed
from qualification_common import HERE, ROOT, digest, invariants, inventory, metadata, write_report
from run_phase164_dense import parser
from run_phase231_foundation import campaign
from run_phase261_integrated import SOURCES
from run_phase297_replay import check, resource
from run_phase317_318_frozen import camera
from run_phase334_kitchen_final import GPU_CEILING, MAP_SHA, shared_admission


STAGE = "349"
ROUNDS = 5
PROOF = "phase291_320/phase349_kitchen_cpu_timing_inputs.json"
PROOF_SHA = "fdeae1c8cc118bfab781c87602947229693c2c48b3af76e76df28c2e7fba409e"
CONTRACT = "phase291_320/PHASE349_KITCHEN_TIMING_DIAGNOSIS_CONTRACT.md"
BACKWARD = "../../../../mlx_gs/training/deterministic_shape.py"
PINS = {
    PROOF: PROOF_SHA,
    BACKWARD: "0ceb8f9c25150b72c201eaa57bddc5960389433509c4f47c256bec7d6b9cbbba",
    "audit_phase349_timing_inputs.py": "69ef05cb745f49d5b98c00b421968222f3c6108f2e7e60e6dab300cac7eee29d",
}


def setup():
    check(all(digest(HERE / path) == bound for path, bound in PINS.items()), "Frozen timing source differs")
    proof = json.loads((HERE / PROOF).read_text())
    spec, saved, arrays, train, poses, intrinsics = frozen.state_fixture()
    check(spec == proof["anchor"] and len(arrays["ids"]) == proof["anchor_population"], "Retained shared state differs")
    expected = [250, 54, 243]
    cases = proof["frozen_cases"]
    check([row["view_index"] for row in cases] == expected and
          all(train[i]["role"] == "train" for i in expected), "Unexpected frozen timing cameras")
    return spec, saved, train, poses, intrinsics, cases


def jobs(stage):
    check(stage == STAGE, "Unexpected timing stage")
    spec, _, _, _, _, _ = setup()
    return [dict(stage=stage, kind="real", workload="kitchen-timing", density="4096x256x192", block=0,
                 mode="same-state-atomic-deterministic", seed=frozen.SEED, gpu_ceiling=GPU_CEILING,
                 checkpoint_sha256=spec["checkpoint_sha256"], proof_sha256=PROOF_SHA)]


def target(mx, row):
    from PIL import Image
    from mlx_gs.preview_checkpoint import read_verified

    root = Path(os.environ["KITCHEN_PHASE329_TRAIN_IMAGES"]).resolve(strict=True)
    check(root.name == "train_images" and row["role"] == "train" and digest(root.parent / "receipt.json") == MAP_SHA,
          "Expected the authenticated train-only staged image")
    payload = read_verified(root / row["name"], row["sha256"], 32 * 2**20)
    with Image.open(BytesIO(payload)) as image:
        check(list(image.size) == row["image_size"], "Training source resolution differs")
        pixels = image.convert("RGB").resize((256, 192), Image.Resampling.LANCZOS)
        rgb = mx.array(np.asarray(pixels, dtype=np.float32) / 255)
    mx.eval(rgb)
    return rgb


def observe(mx, samples, key, work):
    begin = perf_counter()
    result = work()
    mx.eval(result)
    samples[key].append((perf_counter() - begin) * 1000)
    return result


def exact_arrays(left, right):
    check(len(left) == len(right), "Unexpected gradient field count")
    for a, b in zip(left, right, strict=True):
        a, b = np.asarray(a), np.asarray(b)
        check(a.shape == b.shape and a.dtype == b.dtype and np.isfinite(a).all()
              and np.isfinite(b).all() and a.tobytes() == b.tobytes(), "Expected exact finite tensor bytes")


def native_steps(mx, saved, identity, view, rgb_target):
    from mlx_gs.training.deterministic_shape import DeterministicShapeSession
    from mlx_gs.training.practical_session import PracticalSession

    sessions = (PracticalSession, DeterministicShapeSession)
    metrics = defaultdict(list)
    numerical = None
    for repeat in range(-1, ROUNDS):
        pair = {}
        order = (0, 1) if repeat % 2 == 0 else (1, 0)
        for which in order:
            session = sessions[which].load(saved, identity)
            mx.eval(session.params, [o.state for o in session.optimizers.values()], session.score, session.observations)
            start = perf_counter()
            loss, image, grads = session.step(rgb_target, view)
            mx.eval(loss, image, grads)
            elapsed = (perf_counter()-start)*1000
            check(session.steps == 601 and session.last_edit is None, "Shared timing update changed edit boundary")
            pair[which] = (loss, image, grads, session.params)
            if repeat >= 0:
                metrics["atomic" if which == 0 else "deterministic"].append(elapsed)
        a, b = pair[0], pair[1]
        exact_arrays(a[:2], b[:2])
        for before, after in zip(a[2].values(), b[2].values(), strict=True):
            np.testing.assert_allclose(np.asarray(before), np.asarray(after), rtol=3e-4, atol=8e-6)
        for before, after in zip(a[3].values(), b[3].values(), strict=True):
            np.testing.assert_allclose(np.asarray(before), np.asarray(after), rtol=3e-4, atol=8e-6)
        if numerical is None:
            numerical = b
        else:
            exact_arrays([*numerical[:2], *numerical[2].values(), *numerical[3].values()],
                         [*b[:2], *b[2].values(), *b[3].values()])
    return {name: dict(samples_ms=times, median_ms=median(times)) for name, times in metrics.items()}


def projected_stages(mx, params, view, rgb_target):
    from mlx_gs.preview_checkpoint import check_depth_quantization
    from mlx_gs.renderer.projected_metal import composite, kernels
    from mlx_gs.training import deterministic_shape as shape
    from mlx_gs.training.bounded_tiles import MAX_INTERACTIONS, TILE_SIZE, tile_plan
    from mlx_gs.training.differentiable import inverse, project
    from mlx_gs.training.separable_loss import loss_for

    forward_metrics = defaultdict(list)
    for repeat in range(-1, ROUNDS):
        current = defaultdict(list)
        means, cov, radii, visible, depth, colors = observe(mx, current, "projection", lambda: project(params, view))
        check_depth_quantization(depth, visible, xp=mx)
        ids, offsets = observe(mx, current, "tile_planning",
                               lambda: tile_plan(means, radii, visible, depth, view.H, view.W))
        check(0 < ids.size <= MAX_INTERACTIONS, "Shared render exceeds physical interaction envelope")
        conics, opacity = observe(mx, current, "conics_and_opacity",
                                 lambda: (inverse(cov), mx.sigmoid(params["opacities"])))
        bg = mx.zeros((3,), dtype=mx.float32)
        mx.eval(conics, opacity, bg)
        rgb = observe(mx, current, "composite", lambda: composite(
            means, conics, opacity, colors, ids, offsets, bg, view.H, view.W, TILE_SIZE))
        (loss,), (upstream,) = observe(mx, current, "loss_and_image_vjp", lambda: mx.vjp(
            lambda image: loss_for(image, rgb_target), [rgb], [mx.array(1, dtype=mx.float32)]))
        check(bool(mx.isfinite(loss).item()), "Profiled loss is nonfinite")
        if repeat >= 0:
            for label, measurements in current.items():
                forward_metrics[label].extend(measurements)

    candidate_inputs = (means, conics, opacity, colors, params["scales"], params["quaternions"])
    a, b, c, d = cov[:, 0, 0], cov[:, 0, 1], cov[:, 1, 0], cov[:, 1, 1]
    clamped = visible & (a*d-b*c <= 1e-6)
    spec = mx.array([view.W, view.H, TILE_SIZE], dtype=mx.uint32)
    mx.eval(spec, clamped)
    baseline_k = kernels()[1]
    backward_k = shape.backward_kernels()
    args = (candidate_inputs, upstream, params, view, ids, offsets, spec, clamped)
    reference = shape._backward(*args)
    mx.eval(reference)
    order32 = mx.argsort(ids)
    order64 = mx.argsort((ids.astype(mx.uint64) << 32) | mx.arange(ids.size, dtype=mx.uint64))
    stable_order_exact = bool(np.array_equal(np.asarray(order32), np.asarray(order64)))
    paths = ("packed64", "stable32") if stable_order_exact else ("packed64",)
    stage_samples = defaultdict(list)
    sample = defaultdict(list)

    def timed_kernel(label, kernel):
        return lambda **kwargs: observe(mx, sample, label, lambda: kernel(**kwargs))

    class LogicalMX:
        def __getattr__(self, name):
            return getattr(mx, name)

        def argsort(self, keys):
            return observe(mx, sample, "grouping_sort", lambda: mx.argsort(ids if path == "stable32" else keys))

    pixel_count = view.H * view.W
    input_fields = (means, conics, opacity, colors, bg)
    for repeat in range(-1, ROUNDS):
        sample = defaultdict(list)
        atomic = observe(mx, sample, "atomic_composite_backward", lambda: baseline_k(
            inputs=[*input_fields[:4], ids, offsets, bg, spec, upstream], output_shapes=[x.shape for x in input_fields],
            output_dtypes=[mx.float32]*len(input_fields), grid=(pixel_count, 1, 1),
            threadgroup=(min(pixel_count, 128), 1, 1), init_value=0))
        for x, y in zip(reference[:4], atomic[:4], strict=True):
            np.testing.assert_allclose(np.asarray(x), np.asarray(y), rtol=3e-4, atol=8e-6)
        if repeat >= 0:
            stage_samples["atomic_composite_backward"].extend(sample["atomic_composite_backward"])
        for path in (paths if repeat % 2 == 0 else paths[::-1]):
            sample = defaultdict(list)
            wrappers = tuple(timed_kernel(label, kernel) for label, kernel in zip(
                ("factors", "partials", "fixed_reduce"), backward_k, strict=True))
            with patch.object(shape, "backward_kernels", lambda: wrappers), patch.object(shape, "mx", LogicalMX()):
                result = observe(mx, sample, "total_instrumented", lambda: shape._backward(*args))
            exact_arrays(reference, result)
            if repeat >= 0:
                for label, samples in sample.items():
                    stage_samples[path + "_" + label].extend(samples)
    def summarize(samples):
        return {key: dict(samples_ms=value, median_ms=median(value)) for key, value in samples.items()}
    return dict(actual_interactions=ids.size, determinant_clamp_rows=int(mx.sum(clamped).item()),
                stable_id_order_exact=stable_order_exact, instrumented_deterministic_vjp_exact=True,
                rgb_sha256=sha256(np.asarray(rgb).tobytes()).hexdigest(),
                shared_forward=summarize(forward_metrics), backward=summarize(stage_samples))


def work(mx):
    spec, saved, train, poses, intrinsics, cases = setup()
    from mlx_gs.preview_checkpoint import check_depth_quantization
    from mlx_gs.training.practical_session import PracticalSession

    rows = []
    for case in cases:
        index = case["view_index"]
        view = camera(mx, poses[index], intrinsics[index])
        rgb_target = target(mx, train[index])
        before = resource(mx)
        mx.reset_peak_memory()
        session = PracticalSession.load(saved, spec["identity"])
        means = session.params["means"]
        homogeneous = mx.concatenate([means, mx.ones((means.shape[0], 1))], axis=1)
        depths = (view.W2C @ homogeneous.T).T[:, 2]
        check_depth_quantization(depths, depths > 0.01, xp=mx)
        native = native_steps(mx, saved, spec["identity"], view, rgb_target)
        stages = projected_stages(mx, session.params, view, rgb_target)
        rows.append(dict(**case, native=native, **stages, resources=[before, resource(mx)],
                         target_sha256=train[index]["sha256"]))
    native_ratios = [row["native"]["deterministic"]["median_ms"]/row["native"]["atomic"]["median_ms"] for row in rows]
    stable = all(row["stable_id_order_exact"] for row in rows)
    projected_savings = [(row["backward"]["packed64_grouping_sort"]["median_ms"] -
                          row["backward"]["stable32_grouping_sort"]["median_ms"]) /
                         row["native"]["deterministic"]["median_ms"] for row in rows] if stable else []
    return dict(rows=rows, native_median_ratio=median(native_ratios), stable_sort_eligibility=stable,
                median_grouping_savings_fraction=median(projected_savings) if projected_savings else None,
                candidate_sort_signal=bool(stable and median(native_ratios) > 1.05 and median(projected_savings) >= .03),
                train_reads=len(rows), dev_reads=0, final_reads=0)


def worker(args):
    require_inherited_lease()
    job = json.loads(args.worker)
    check(job in jobs(STAGE), "Unexpected timing worker")
    expected = json.loads((HERE / "phase291_320/wheels.json").read_text())
    actual = json.loads((args.out.parent / "wheel_cache_manifest.json").read_text())
    check(actual == expected and not actual["missing"], "Timing worker dependency inventory differs")
    import mlx.core as mx

    mx.set_cache_limit(6 * 2**30)
    try:
        result = work(mx)
    finally:
        sleep(4)
    checksums = {str(row["view_index"]): row["rgb_sha256"] for row in result["rows"]}
    write_report(args.out, dict(status="PASS", job=job, invariants=invariants(), runtime=metadata(),
                                dependency_inventory_sha=hash_inventory(inventory()), result=result,
                                output_checksums=checksums))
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
    check(args.resume_from is None and args.stop_after is None, "Timing matrix must run complete and fresh")
    with patch.object(admission, "CEILING", GPU_CEILING), patch.object(training_lease, "stable_gate", shared_admission):
        return campaign(args, STAGE, Path(__file__).name, jobs, summarize, (
            *SOURCES, CONTRACT, *PINS, "run_phase181_matched_capacity.py", "run_phase297_replay.py",
            "run_phase317_318_frozen.py", "run_phase331_kitchen_three_arm.py", "run_phase334_kitchen_final.py",
            "freeze_phase334_kitchen_scoring.py", "phase291_320/wheels.json",
        ))


if __name__ == "__main__":
    sys.exit(main())
