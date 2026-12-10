"""Guard a byte-exact world-gradient projection-fork diagnostic before timing."""
from contextlib import nullcontext
import json
from pathlib import Path
from statistics import median
import sys
from time import perf_counter, sleep
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import phase191_training_lease as training_lease
import run_phase181_matched_capacity as admission
from phase138_checkpoint import hash_inventory
from phase140_gpu_lease import require_inherited_lease
from phase147_evidence import indexed
from qualification_common import HERE, digest, invariants, inventory, metadata, write_report
from run_phase164_dense import parser
from run_phase231_foundation import campaign
from run_phase297_replay import check, resource
from run_phase334_kitchen_final import GPU_CEILING, shared_admission
from run_phase375_integrated_directional_vjp import CAPTURES, FIELDS, PINS, SELECTED, capture_path, cpu_mask, inputs

STAGE = "381"
P375 = "39f4a1f25eba5d8d230cda153c4d802b0a18e90c4c8fe0d8b0d5ef2daaf81301"
SAMPLES = 5
CACHE_LIMIT = 6*2**30
ALLOCATION_LIMIT = 13*2**30


def jobs(stage):
    check(stage == STAGE and GPU_CEILING == 15 and digest(HERE / "run_phase375_integrated_directional_vjp.py") == P375
          and all(digest(HERE / path) == sha for path, sha in PINS.items()), "Frozen projection-fork source differs")
    return [dict(stage=stage, kind="real", workload="projection-fork", density="4096x2-scenes", block=0,
                 mode="exact-gradient-before-timing", seed=368, gpu_ceiling=GPU_CEILING,
                 captures={name: digest(capture_path(name)) for name in CAPTURES})]


def cases():
    for scene in CAPTURES:
        with np.load(capture_path(scene), allow_pickle=False) as native:
            width, height, pose, intrinsics, values = inputs(scene, native)
            scenarios = {kind: native[f"{kind}_upstream"] for kind in ("loss", "signed")}
            expected = np.flatnonzero(cpu_mask(native, values, "signed")).tolist()
            check(expected == SELECTED[scene], "Frozen eligibility differs")
        for kind, forced in (("loss", False), ("signed", False), ("signed", True)):
            label = f"{scene}-{kind}" + ("-forced-empty" if forced else "")
            yield label, width, height, pose, intrinsics, values, scenarios[kind], ([] if forced else expected)


def vjp(mx, renderer, params, view, upstream):
    def draw(*values):
        return renderer(dict(zip(FIELDS, values, strict=True)), view, directional=True)

    tick = perf_counter()
    (image,), gradients = mx.vjp(draw, params, [upstream])
    mx.eval(image, gradients)
    return (image, *gradients), perf_counter() - tick


def compare(left, right):
    return {name: a.shape == b.shape and a.dtype == b.dtype and a.tobytes() == b.tobytes()
            for name, a, b in zip(("rgb", *FIELDS), left, right, strict=True)}


def arrays(result):
    return tuple(np.asarray(value) for value in result)


def experiment(mx, directory):
    from mlx_gs.training import directional_mean
    from mlx_gs.training.deterministic_shape_keyfix import render as original

    sys.path.insert(0, str(HERE / "phase291_320"))
    from phase381_projection_fork import render as fork

    operands = []
    for label, width, height, pose, intrinsics, values, upstream, selected in cases():
        view = SimpleNamespace(W=width, H=height, W2C=mx.array(pose), fx=float(intrinsics[0]),
                               fy=float(intrinsics[1]), cx=float(intrinsics[2]), cy=float(intrinsics[3]))
        operands.append((label, list(map(mx.array, values)), view, mx.array(upstream), selected))
    actual_pullback = directional_mean.pullback
    parity, archive = {}, {}

    def eligibility_context(selected):
        if selected:
            return nullcontext()
        return patch.object(directional_mean, "eligibility",
                            side_effect=lambda cov, depths, clamped: mx.zeros(depths.shape, dtype=mx.bool_))

    for name, params, view, upstream, selected in operands:
        records = {}
        outputs = {}
        for role, renderer in (("v4", original), ("fork", fork)):
            calls = []

            def trace(*args, **kwargs):
                out = actual_pullback(*args, **kwargs)
                calls.append(out[0])
                return out

            with eligibility_context(selected), patch.object(directional_mean, "pullback", side_effect=trace):
                result, _ = vjp(mx, renderer, params, view, upstream)
            outputs[role] = arrays(result)
            records[role] = [np.flatnonzero(np.asarray(mask)).tolist() for mask in calls]
            for field, value in zip(("rgb", *FIELDS), outputs[role], strict=True):
                archive[f"{name}_{role}_{field}"] = value
        expected = [selected] if selected else []
        exact = compare(outputs["v4"], outputs["fork"])
        finite = all(np.isfinite(a).all() for row in outputs.values() for a in row)
        parity[name] = dict(exact=exact, expected_pullback_rows=expected, observed_pullback_rows=records,
                            passed=finite and all(exact.values()) and records["v4"] == records["fork"] == expected)
        check(mx.get_active_memory() + mx.get_cache_memory() <= ALLOCATION_LIMIT, "Fork probe exceeded allocation cap")
    accepted = all(case["passed"] for case in parity.values())
    times, timing_mismatch = {}, None
    if accepted:
        for name, params, view, upstream, selected in operands:
            if not selected:
                continue
            reference = tuple(archive[f"{name}_v4_{field}"] for field in ("rgb", *FIELDS))
            samples = {"v4": [], "fork": []}
            pair = (("v4", original), ("fork", fork))
            for trial in range(-1, SAMPLES):
                for role, renderer in (pair if trial % 2 == 0 else reversed(pair)):
                    result, elapsed = vjp(mx, renderer, params, view, upstream)
                    observed = arrays(result)
                    exact = compare(reference, observed)
                    if not all(exact.values()):
                        timing_mismatch = dict(case=name, role=role, trial=trial, exact=exact)
                        for field, value in zip(("rgb", *FIELDS), observed, strict=True):
                            archive[f"timing_miss_{name}_{role}_{field}"] = value
                        break
                    if trial >= 0:
                        samples[role].append(elapsed)
                check(mx.get_active_memory() + mx.get_cache_memory() <= ALLOCATION_LIMIT, "Fork timing exceeded allocation cap")
                if timing_mismatch is not None:
                    break
            if timing_mismatch is not None:
                break
            times[name] = dict(samples=samples, medians={k: median(v) for k, v in samples.items()})
    output = directory / "phase381_projection_fork_outputs.npz"
    with output.open("xb") as stream:
        np.savez(stream, **archive)
    return dict(parity=parity, exact_gate=accepted, timed_after_exact_gate=accepted,
                timing_complete=len(times) == 4 and timing_mismatch is None,
                timing_mismatch=timing_mismatch, timings=times,
                outputs_sha256=digest(output), training_updates=0, image_pixel_reads=0)


def worker(args):
    require_inherited_lease()
    job = json.loads(args.worker)
    check(job in jobs(STAGE), "Unexpected Phase 381 job")
    expected = json.loads((HERE / "phase291_320/wheels.json").read_bytes())
    actual = json.loads((args.out.parent / "wheel_cache_manifest.json").read_bytes())
    check(actual == expected and not actual["missing"], "Unexpected probe dependencies")
    import mlx.core as mx

    mx.set_cache_limit(CACHE_LIMIT)
    before = resource(mx)
    try:
        with mx.stream(mx.gpu):
            result = experiment(mx, args.out.parent)
        result["resources"] = [before, resource(mx)]
    finally:
        sleep(4)
    write_report(args.out, dict(status="PASS", job=job, invariants=invariants(), runtime=metadata(),
                                dependency_inventory_sha=hash_inventory(inventory()), result=result,
                                output_checksums={"native_outputs": result["outputs_sha256"]}))
    return 0


def summarize(rows, stage):
    result, = indexed(rows, jobs(stage)).values()
    return result["result"]


def main():
    cli = parser()
    cli.add_argument("--cpu-preflight", action="store_true")
    args = cli.parse_args()
    if args.worker:
        return worker(args)
    if args.cpu_preflight:
        checked = {name: dict(size=[width, height], selected=rows, rows=len(values[0]))
                   for name, width, height, _, _, values, _, rows in cases()}
        write_report(args.out, dict(status="PASS", jobs=jobs(STAGE), scenarios=checked, image_pixel_reads=0))
        return 0
    check(args.resume_from is None and args.stop_after is None, "Probe must run as one fresh worker")
    sources = (*PINS, "run_phase375_integrated_directional_vjp.py",
               "phase291_320/phase381_projection_fork.py", "phase291_320/PHASE381_PROJECTION_FORK_CONTRACT.md",
               "phase291_320/phase381_cpu_preflight.json", "phase291_320/wheels.json",
               "run_phase334_kitchen_final.py", "run_phase363_reduced_mean_vjp.py",
               "phase291_320/audit_phase364_conditioning.py", "phase291_320/phase364_conditioning_readback.json",
               "phase291_320/phase353_full_budget_readback.json", "phase291_320/phase341_streamed_fixture_readback.json",
               "phase291_320/phase358_room_cpu_readback.json", "phase291_320/phase358_room_native_readback.json",
               "../../../../mlx_gs/training/differentiable.py", "../../../../mlx_gs/training/bounded_tiles_keyfix.py",
               "../../../../mlx_gs/training/deterministic_shape.py", "../../../../mlx_gs/renderer/projected_metal.py")
    with (patch.object(admission, "CEILING", GPU_CEILING), patch.object(training_lease, "stable_gate", shared_admission)):
        return campaign(args, STAGE, Path(__file__).name, jobs, summarize, sources)


if __name__ == "__main__":
    sys.exit(main())
