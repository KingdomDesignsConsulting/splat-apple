"""Measure synchronized pieces of the existing directional pullback on retained native inputs."""
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
import sys
from time import perf_counter_ns, sleep
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import phase191_training_lease as training_lease
import run_phase181_matched_capacity as admission
from phase138_checkpoint import hash_inventory
from phase140_gpu_lease import require_inherited_lease
from phase147_evidence import indexed
from qualification_common import HERE, digest, invariants, inventory, metadata, write_report
from run_phase164_dense import memory, parser
from run_phase231_foundation import campaign
from run_phase297_replay import check, resource
from run_phase334_kitchen_final import GPU_CEILING, shared_admission
from run_phase375_integrated_directional_vjp import (
    CAPTURES, SELECTED, capture_path, cpu_mask, inputs,
)
from mlx_gs.training.directional_mean import _selected_worklist
from phase368_mean_vjp_reference import FIELDS, PROJECTED

STAGE = "377"
MAX_VISITS = 2_000_000
SAMPLES = 7
WARM_PAIRS = 2
MAX_EXPECTED = {"kitchen": (1, 310), "room": (32, 37032)}
PINS = {
    "run_phase375_integrated_directional_vjp.py": "39f4a1f25eba5d8d230cda153c4d802b0a18e90c4c8fe0d8b0d5ef2daaf81301",
    "run_phase368_real_scene_mean_vjp.py": "b12ab946801c145b942ea2da9a59c472490f592feebf27584eb27af05885a0dc",
    "../../../../mlx_gs/training/directional_mean.py": "d3e443afb98b6f630ec1416ba0b8cbe95ccf67740fc0bb259c5890ae64ff817b",
    "../../../../mlx_gs/training/deterministic_shape_keyfix.py": "f7e5efa839d321cc8c3ae2bad39e034f1a23caf83b8a08a58e3c211920ba6e5d",
}
CONTRACT = "phase291_320/PHASE377_DIRECTIONAL_MECHANISM_CONTRACT.md"
PREFLIGHT = "phase291_320/phase377_cpu_preflight.json"

SCATTER = """
uint i=thread_position_in_grid.x;
if (i>=size[0] || !keep[i]) return;
uint left=0, right=size[1];
while (left<right) {
    uint middle=left+(right-left)/2;
    if (uint(offsets[middle+1])<=i) left=middle+1;
    else right=middle;
}
uint k=prefix[i]-1;
work[2*k]=left;
work[2*k+1]=i;
rows[k]=uint(ids[i]);
visits[k]=ulong(offsets[left+1]-offsets[left]);
"""


def hashes(arrays):
    return [sha256(np.asarray(value).tobytes()).hexdigest() for value in arrays]


def equal_values(left, right):
    for a, b in zip(left, right, strict=True):
        a, b = np.asarray(a), np.asarray(b)
        if a.dtype != b.dtype or a.shape != b.shape or a.tobytes() != b.tobytes():
            return False
    return True


def independent_worklist(ids, offsets, mask):
    positions, tile_ids, sizes, rows = [], [], [], []
    for tile_id, (start, end) in enumerate(zip(offsets[:-1], offsets[1:], strict=True)):
        positions_in_tile = np.flatnonzero(mask[ids[start:end]]) + start
        for position in positions_in_tile:
            positions.append(int(position))
            tile_ids.append(tile_id)
            sizes.append(int(end-start))
            rows.append(int(ids[position]))
    order = sorted(range(len(rows)), key=rows.__getitem__)
    counts = np.bincount(rows, minlength=mask.size).tolist()
    ptr = [0]
    for value in counts:
        ptr.append(ptr[-1]+value)
    return (np.column_stack((tile_ids, positions)).astype(np.uint32),
            np.array(order, dtype=np.uint32), np.array(ptr, dtype=np.uint32), sum(sizes))


def metadata_for(native, scene):
    width, height, pose, intrinsics, values = inputs(scene, native)
    mask = cpu_mask(native, values, "loss")
    ids, offsets = native["ids"], native["offsets"]
    check(np.flatnonzero(mask).tolist() == SELECTED[scene]
          and ids.dtype == offsets.dtype == np.int32 and ids.size <= MAX_VISITS
          and offsets.size == ((width+15)//16)*((height+15)//16)+1,
          "Frozen directional selection or list layout differs")
    work, order, ptr, visits = _selected_worklist(ids, offsets, mask, MAX_VISITS)
    independent = independent_worklist(ids, offsets, mask)
    check(equal_values((work, order, ptr), independent[:3]) and visits == independent[3]
          and (len(work), visits) == MAX_EXPECTED[scene], "Directional worklist differs from CPU oracle")
    return width, height, pose, intrinsics, values, mask, (work, order, ptr), visits


def jobs(stage):
    check(stage == STAGE and GPU_CEILING == 15 and all(digest(HERE/path) == sha for path, sha in PINS.items()),
          "Frozen production source or stage differs")
    return [dict(stage=stage, kind="real", workload="retained-kitchen-room", density="4096-native-rows",
                 block=0, mode="isolated-pullback-mechanism", seed=368, gpu_ceiling=GPU_CEILING,
                 capture_sha256={scene: digest(capture_path(scene)) for scene in CAPTURES},
                 rows=SELECTED)]


def stopwatch(action):
    start = perf_counter_ns()
    value = action()
    elapsed = perf_counter_ns()-start
    check(elapsed > 0, "Invalid mechanism sample")
    return value, elapsed


@lru_cache(maxsize=1)
def compactor():
    import mlx.core as mx

    return mx.fast.metal_kernel(
        "phase377_directional_plan", ["keep", "prefix", "offsets", "ids", "size"],
        ["work", "rows", "visits"], SCATTER,
    )


def device_plan(mx, ids, offsets, selected):
    keep = selected[ids]
    prefix = mx.cumsum(keep.astype(mx.uint32), dtype=mx.uint32)
    n = int(prefix[-1].item())
    check(0 < n <= MAX_VISITS, "Unexpected diagnostic device-plan size")
    size = mx.array([ids.size, offsets.size-1], dtype=mx.uint32)
    work, rows, visits = compactor()(
        inputs=[keep, prefix, offsets, ids, size], output_shapes=[(n, 2), (n,), (n,)],
        output_dtypes=[mx.uint32, mx.uint32, mx.uint64], grid=(ids.size, 1, 1), threadgroup=(128, 1, 1),
    )
    visits_sum = mx.sum(visits)
    check(visits.dtype == visits_sum.dtype == mx.uint64, "Candidate visit preflight lost uint64 arithmetic")
    total = int(visits_sum.item())
    check(0 < total <= MAX_VISITS, "Candidate device plan exceeds directional visit budget")
    ordered = mx.argsort((rows.astype(mx.uint64) << 32) | mx.arange(n, dtype=mx.uint64)).astype(mx.uint32)
    counts = mx.zeros((selected.size,), dtype=mx.int32).at[rows.astype(mx.int32)].add(mx.ones((n,), dtype=mx.int32))
    ptr = mx.concatenate((mx.zeros((1,), dtype=mx.uint32), mx.cumsum(counts.astype(mx.uint32), dtype=mx.uint32)))
    mx.eval(work, ordered, ptr)
    return (work, ordered, ptr), total


def summarize_times(samples):
    return {name: dict(samples_ns=[row[name] for row in samples],
                       median_ms=median(row[name] for row in samples)/1e6)
            for name in samples[0]}


def analyze_native(mx, scene, native, *, qualification_only=False):
    from mlx_gs.training import directional_mean as core
    from mlx_gs.training.differentiable import inverse, project

    width, height, pose, intrinsics, values, expected_mask, expected_plan, expected_visits = metadata_for(native, scene)
    view = SimpleNamespace(W=width, H=height, W2C=mx.array(pose), fx=float(intrinsics[0]), fy=float(intrinsics[1]),
                           cx=float(intrinsics[2]), cy=float(intrinsics[3]))
    params = dict(zip(FIELDS, map(mx.array, values), strict=True))
    means, conics, opacity, colors = (mx.array(native[n]) for n in PROJECTED)
    covariance, depths, clamped = (mx.array(native[n]) for n in ("covariance", "depths", "clamped"))
    ids, offsets = (mx.array(native[n]) for n in ("ids", "offsets"))
    upstream = mx.array(native["loss_upstream"])
    d_m, d_q = mx.array(native["loss_projected_means"]), mx.array(native["loss_projected_conics"])
    projected = means, conics, opacity, colors, params["scales"], params["quaternions"]
    mx.eval(params, projected, covariance, depths, clamped, ids, offsets, upstream, d_m, d_q, view.W2C)

    def eligible():
        selected = core.eligibility(covariance, depths, clamped)
        check(bool(mx.any(selected).item()), "Retained capture did not activate")
        return selected

    def host_values(selected):
        return np.asarray(ids), np.asarray(offsets), np.asarray(selected)

    def cpu_plan(arrays):
        return _selected_worklist(*arrays, MAX_VISITS)

    def upload(plan):
        arrays = tuple(map(mx.array, plan[:3]))
        mx.eval(arrays)
        return arrays

    def old_world():
        def original_geometry(world):
            center, cov, *_ = project({**params, "means": world}, view)
            return center, inverse(cov)

        _, (world,) = mx.vjp(original_geometry, [params["means"]], [d_m, d_q])
        mx.eval(world)
        return world

    n = int(depths.size)
    factor, tile, reduce = core._pullback_kernels()

    def factors(selected):
        values_in = mx.concatenate((means, depths[:, None], params["scales"], params["quaternions"]), axis=1)
        camera = mx.concatenate((view.W2C.reshape(-1), mx.array(intrinsics, dtype=mx.float32)))
        count = mx.array([n], dtype=mx.uint32)
        frames, = factor(
            inputs=[values_in, camera, selected.astype(mx.uint32), count], output_shapes=[(n, core._FRAME_SIZE)],
            output_dtypes=[mx.float32], grid=(n, 1, 1), threadgroup=(min(n, 64), 1, 1), init_value=0,
        )
        check(bool(mx.all(mx.isfinite(frames)).item()), "Selected factors nonfinite")
        return frames, count

    def finish(frames_and_count, plan, timings):
        frames, count = frames_and_count
        work, order, ptr = plan
        size = mx.array([width, height], dtype=mx.uint32)
        interactions = len(work)

        def replay():
            partials, = tile(
                inputs=[means, conics, opacity, colors, ids, offsets, upstream, frames, work, size],
                output_shapes=[(interactions, 3)], output_dtypes=[mx.float32],
                grid=(interactions*256, 1, 1), threadgroup=(256, 1, 1),
            )
            mx.eval(partials)
            return partials

        def reduce_and_check(partials):
            result, = reduce(
                inputs=[partials, order, ptr, count], output_shapes=[(n, 3)], output_dtypes=[mx.float32],
                grid=(n*3, 1, 1), threadgroup=(min(n*3, 128), 1, 1),
            )
            check(bool((mx.all(mx.isfinite(partials)) & mx.all(mx.isfinite(result))).item()),
                  "Directional gradient result nonfinite")
            return result

        if timings is None:
            return reduce_and_check(replay())
        partials, timings["tile_replay_separately_fenced"] = stopwatch(replay)
        result, timings["ordered_reduction_and_finite_fence"] = stopwatch(lambda: reduce_and_check(partials))
        return result

    checked_mask = eligible()
    check(equal_values((checked_mask,), (expected_mask,)), "Native selected mask differs")
    _, existing = core.pullback(projected, upstream, view, ids, offsets, covariance, depths, clamped,
                                selected=checked_mask)
    baseline = old_world()
    check(equal_values((baseline,), (native["loss_original_world_means"],)),
          "Standalone ordinary position VJP differs from retained integrated baseline")

    # The experimental device plan is never timed unless both its plan and replay are exact.
    device, device_visits = device_plan(mx, ids, offsets, checked_mask)
    check(equal_values(device, expected_plan) and device_visits == expected_visits,
          "Experimental compacted device worklist differs from production CPU plan")
    check(equal_values((finish(factors(checked_mask), device, None),), (existing,)),
          "Experimental device worklist changed directional result")

    qualified = dict(scene=scene, selected_rows=SELECTED[scene], raw_interactions=ids.size,
                     selected_interactions=len(expected_plan[0]), checked_tile_visits=expected_visits,
                     staged_directional_matches_production=True, device_plan_and_directional_result_exact=True,
                     ordinary_baseline_matches_retained=True, plan_sha256=hashes(expected_plan),
                     directional_gradient_sha256=hashes((existing,))[0],
                     ordinary_gradient_sha256=hashes((baseline,))[0])
    check(equal_values((finish(factors(checked_mask), tuple(map(mx.array, expected_plan)), None),), (existing,)),
          "Staged production host worklist changed directional result")
    if qualification_only:
        return qualified

    samples = []
    for index in range(-WARM_PAIRS, SAMPLES):
        timings = {}
        selected, timings["eligibility_and_any_fence"] = stopwatch(eligible)
        baseline_step, timings["ordinary_world_projection_vjp_fenced"] = stopwatch(old_world)
        sequence = ("host", "device") if index%2 == 0 else ("device", "host")
        plans = {}
        for which in sequence:
            if which == "host":
                def complete_host_plan():
                    plan = cpu_plan(host_values(selected))
                    return upload(plan), plan[3]

                pair, timings["host_plan_fenced"] = stopwatch(complete_host_plan)
            else:
                pair, timings["experimental_device_plan_fenced"] = stopwatch(
                    lambda: device_plan(mx, ids, offsets, selected))
            plans[which], visits = pair
            check(equal_values(plans[which], expected_plan) and visits == expected_visits,
                  f"{which} plan changed")
        host, timings["host_materialize_mask_ids_offsets"] = stopwatch(lambda: host_values(selected))
        plan, timings["host_stable_worklist"] = stopwatch(lambda: cpu_plan(host))
        uploaded, timings["host_plan_array_materialization"] = stopwatch(lambda: upload(plan))
        check(equal_values(uploaded, expected_plan) and plan[3] == expected_visits,
              "Separately staged host plan changed")
        frame, timings["directional_factors_and_finite_fence"] = stopwatch(lambda: factors(selected))
        result = finish(frame, plans["host"], timings)
        check(equal_values((result, baseline_step), (existing, baseline)), "Staged pullbacks differ from original bytes")
        if index >= 0:
            samples.append(timings)
    return dict(**qualified, timings=summarize_times(samples), warmups=WARM_PAIRS, samples=SAMPLES,
                final_allocator=memory(mx))


def worker(args):
    require_inherited_lease()
    job = json.loads(args.worker)
    check(job in jobs(STAGE), "Unexpected directional mechanism job")
    expected = json.loads((HERE/"phase291_320/wheels.json").read_bytes())
    actual = json.loads((args.out.parent/"wheel_cache_manifest.json").read_bytes())
    check(actual == expected and not actual["missing"], "Unexpected isolated dependency archive")
    import mlx.core as mx

    mx.set_cache_limit(6*2**30)
    before = resource(mx)
    try:
        verified, measured = {}, {}
        with mx.stream(mx.gpu):
            for scene in CAPTURES:
                with np.load(capture_path(scene), allow_pickle=False) as native:
                    verified[scene] = analyze_native(mx, scene, native, qualification_only=True)
            for scene in CAPTURES:
                with np.load(capture_path(scene), allow_pickle=False) as native:
                    measured[scene] = analyze_native(mx, scene, native)
                check(all(measured[scene][k] == value for k, value in verified[scene].items()),
                      "Qualified mechanism bytes changed before timing")
        result = dict(verified_before_timing=verified, cases=measured, resources=[before, resource(mx)],
                      source_image_reads=0, target_pixel_reads=0, dev_reads=0, final_reads=0, optimizer_updates=0)
    finally:
        sleep(4)
    write_report(args.out, dict(status="PASS", job=job, invariants=invariants(), runtime=metadata(),
                                dependency_inventory_sha=hash_inventory(inventory()), result=result,
                                output_checksums={scene: r["directional_gradient_sha256"]
                                                  for scene, r in measured.items()}))
    return 0


def summarize(rows, stage):
    report, = [item["result"] for item in indexed(rows, jobs(stage)).values()]
    return dict(cases=report["cases"], all_exact=all(r["device_plan_and_directional_result_exact"]
                                                   for r in report["cases"].values()),
                qualified_both_before_timing=len(report["verified_before_timing"]) == 2,
                target_pixel_reads=0, dev_reads=0, final_reads=0)


def main():
    cli = parser()
    cli.add_argument("--cpu-preflight", action="store_true")
    args = cli.parse_args()
    if args.worker:
        return worker(args)
    if args.cpu_preflight:
        cases = {}
        for scene in CAPTURES:
            with np.load(capture_path(scene), allow_pickle=False) as native:
                *_, mask, work, visits = metadata_for(native, scene)
                cases[scene] = dict(selected_rows=np.flatnonzero(mask).tolist(), interactions=len(work[0]),
                                    visits=visits, plan_sha256=hashes(work), raw_interactions=native["ids"].size)
        write_report(args.out, dict(status="PASS", jobs=jobs(STAGE), cases=cases, pixel_reads=0))
        return 0
    check(args.resume_from is None and args.stop_after is None, "The complete mechanism worker must run fresh")
    check(digest(HERE / PREFLIGHT) == "2651b073b94fbbc0525ea827a8f58b908844f0ef803f2f9e58612cc454aabe30", "Frozen CPU preflight differs")
    sources = (*PINS, CONTRACT, PREFLIGHT, "phase291_320/wheels.json", "run_phase334_kitchen_final.py",
               "phase291_320/phase368_real_scene_mean_vjp_readback.json", "phase291_320/phase368_mean_vjp_reference.py",
               "../../../../mlx_gs/training/differentiable.py", "../../../../mlx_gs/renderer/projection.py",
               "../../../../mlx_gs/renderer/projected_metal.py")
    with (patch.object(admission, "CEILING", GPU_CEILING),
          patch.object(training_lease, "stable_gate", shared_admission)):
        return campaign(args, STAGE, Path(__file__).name, jobs, summarize, sources)


if __name__ == "__main__":
    sys.exit(main())
