"""Leased tile-depth key diagnostic for synthetic and retained checkpoint fixtures."""
import hashlib
import json
from pathlib import Path
import sys
from time import sleep
from types import SimpleNamespace

from phase138_checkpoint import hash_inventory
from phase140_gpu_lease import require_inherited_lease
from phase147_evidence import indexed
from qualification_common import HERE, ROOT, digest, invariants, inventory, metadata, write_report
from run_phase164_dense import parser
from run_phase231_foundation import campaign
from run_phase261_integrated import SOURCES
from run_phase295_control import verify_sources
from run_phase297_replay import CASES, CONTROL, EVIDENCE, check, resource
from run_phase299_shape_probe import CAPTURES, INPUTS

STAGE = "322"
TILE = 16


def jobs(stage):
    verify_sources()
    check(stage == STAGE, "Unexpected experiment stage")
    return [dict(stage=stage, kind="contract", workload="tile-key-spill", density="multicase",
                 block=0, mode="tile-key-correction", seed=32201, gpu_ceiling=35)]


def synthetic():
    """Each tuple contains inputs plus an independently enumerated fixed list."""
    yield (
        "even_tile_spill", 16, 32, [[24, 8], [8, 8]], [1, 1], [1, 40],
        [0, 1], [1, 0], [0, 1, 2],
    )
    yield (
        "odd_tile_wrap", 16, 32, [[24, 8], [24.2, 8.3]], [1, 1], [40, 1],
        [0, 1], [1, 0], [0, 0, 2],
    )
    yield (
        "invisible_depth_extremum", 16, 32, [[24, 8], [8, 8], [26, 13]], [1, 1, 1],
        [1, 2, -(2**40)], [0, 1], [1, 0], [0, 1, 2],
    )
    yield (
        "partial_halo_equal_depth", 19, 23, [[15.7, 15.8], [19, 17], [18, 15.8]],
        [3, 1, 1.5], [2.2, 2.2, 5.1], [0, 0, 2, 0, 0, 1, 2], [0, 0, 2, 0, 0, 1, 2],
        [0, 1, 3, 4, 7],
    )


def footprint_reference(np, xy, radii, visible, depths, height, width):
    """Independent expansion and stable tuple sorting from materialized projections."""
    cols, rows = (width + TILE - 1) // TILE, (height + TILE - 1) // TILE
    counts = np.zeros(rows * cols, dtype=np.int32)
    low, high = depths.min(), depths.max()
    bins = ((depths - low) / (high - low + np.float32(1e-6)) *
            np.float32(2**32)).astype(np.uint64)
    records = []
    for gauss, ((x, y), radius, active) in enumerate(zip(xy, radii, visible, strict=True)):
        if not active:
            continue
        left, right = np.clip(np.floor(np.array([x - radius, x + radius]) / TILE).astype(int),
                              0, cols - 1)
        top, bottom = np.clip(np.floor(np.array([y - radius, y + radius]) / TILE).astype(int),
                              0, rows - 1)
        for ty in range(top, bottom + 1):
            for tx in range(left, right + 1):
                tile = ty * cols + tx
                counts[tile] += 1
                records.append((tile, int(bins[gauss]), gauss))
    legacy = sorted(records, key=lambda rec: (rec[0] << 32) | rec[1])
    fixed = sorted(records, key=lambda rec: (rec[0], min(rec[1], 2**32 - 1)))
    return [r[2] for r in legacy], [r[2] for r in fixed], np.r_[0, counts.cumsum()], {
        "interactions": len(records),
        "saturated_interactions": sum(depth_bin >= 2**32 for _, depth_bin, _ in records),
    }


def probe_synthetic(mx, np):
    from mlx_gs.renderer.projected_metal import composite
    from mlx_gs.training.bounded_tiles import tile_plan as legacy_plan
    from mlx_gs.training.bounded_tiles_keyfix import tile_plan as corrected_plan
    from mlx_gs.training.gradient_reference import compare, difference, render

    rows = []
    rng = np.random.default_rng(32201)
    for name, h, w, means, radii, depths, old_ids, new_ids, offsets in synthetic():
        n = len(means)
        xy = np.array(means, dtype=np.float32)
        radii, depths = map(lambda v: np.asarray(v, dtype=np.float32), (radii, depths))
        visible = depths > 0
        old, new, layout, counts = footprint_reference(np, xy, radii, visible, depths, h, w)
        check(old == old_ids and new == new_ids and layout.tolist() == offsets,
              "Synthetic fixture disagrees with independent enumeration")
        args = tuple(mx.array(x) for x in (xy, radii, visible, depths)) + (h, w)
        old, new = legacy_plan(*args), corrected_plan(*args)
        plans_match = (
            np.array_equal(old[0], old_ids) and np.array_equal(new[0], new_ids) and
            np.array_equal(old[1], offsets) and np.array_equal(new[1], offsets)
        )
        values = (
            xy, np.broadcast_to([[1.31, .09], [.09, 1.22]], (n, 2, 2)).astype(np.float32),
            np.linspace(.32, .87, n, dtype=np.float32)[:, None],
            rng.uniform(.1, .9, size=(n, 3)).astype(np.float32), np.zeros(3, dtype=np.float32),
        )
        v = [mx.array(x) for x in values]
        upstream = rng.uniform(-.11, .19, size=(h, w, 3)).astype(np.float32)
        cotangent = mx.array(upstream)

        def screen(plan):
            ids, cuts = plan
            return lambda m, q, a, c, b: composite(m, q, a, c, ids, cuts, b, h, w, TILE)

        images, comparisons = {}, {}
        for mode, plan, expected in (("legacy", old, old_ids), ("corrected", new, new_ids)):
            (observed,), gradients = mx.vjp(screen(plan), v, [cotangent])
            images[mode] = np.asarray(observed)

            def reference(values):
                return render(values, np.array(expected), np.array(offsets), h, w, TILE)

            expected_rgb = reference(values)
            expected_gradient = difference(lambda x: np.sum(reference(x) * upstream), values)
            comparison = {
                field: compare(grad, expected, atol=3e-5, rtol=5e-4)
                for field, grad, expected in zip(("means", "conics", "opacity", "colors", "background"),
                                                 gradients, expected_gradient, strict=True)
            }
            comparison["rgb"] = compare(observed, expected_rgb, atol=2e-6, rtol=2e-6)
            comparisons[mode] = comparison
        same_rgb = images["legacy"].tobytes() == images["corrected"].tobytes()
        expected_match = old_ids == new_ids
        rows.append(dict(
            fixture=name, plans_match=bool(plans_match), old_ids=old_ids, corrected_ids=new_ids,
            offsets=offsets, bitwise_rgb_equal=same_rgb, interactions=counts,
            max_rgb_difference=float(np.max(np.abs(images["legacy"] - images["corrected"]))),
            oracle_comparisons=comparisons,
            passed=bool(plans_match and same_rgb == expected_match and
                        all(v["passed"] for arm in comparisons.values() for v in arm.values())),
        ))

    def cap_probe():
        n = 489  # Full 64x64 tile coverage gives 2,002,944 interactions.
        try:
            corrected_plan(mx.full((n, 2), 512, dtype=mx.float32), mx.full((n,), 1024, dtype=mx.float32),
                      mx.full((n,), True, dtype=mx.bool_), mx.ones((n,), dtype=mx.float32), 1024, 1024)
        except MemoryError:
            return True
        return False

    empty = corrected_plan(mx.zeros((1, 2), dtype=mx.float32), mx.ones((1,), dtype=mx.float32),
                           mx.full((1,), False, dtype=mx.bool_), mx.ones((1,), dtype=mx.float32), 19, 23)
    empty_pass = empty[0].size == 0 and np.array_equal(empty[1], [0, 0, 0, 0, 0])
    return dict(rows=rows, cap_pass=cap_probe(), empty_pass=bool(empty_pass))


def probe_retained(mx, np):
    from mlx_gs.renderer.projected_metal import composite
    from mlx_gs.training.bounded_tiles import tile_plan as legacy_plan
    from mlx_gs.training.bounded_tiles_keyfix import tile_plan as corrected_plan
    from mlx_gs.training.differentiable import inverse, project
    from mlx_gs.training.practical_session import PracticalSession

    reports = []
    for case, (capture_name, capture_sha) in INPUTS.items():
        base, checkpoint_sha, identity, *_ = CASES[case]
        path = (EVIDENCE / base).with_suffix(".private.splat")
        capture = CAPTURES / capture_name
        check(digest(path) == checkpoint_sha and digest(capture) == capture_sha,
              "Phase 297 checkpoint or projection capture differs")
        session = PracticalSession.load(path, identity)
        with np.load(capture, allow_pickle=False) as data:
            height, width = data["rgb"].shape[:2]
            fx, fy, cx, cy = map(float, data["intrinsics"])
            camera = SimpleNamespace(H=height, W=width, W2C=mx.array(data["W2C"]),
                                     fx=fx, fy=fy, cx=cx, cy=cy)
            xy, covariance, radii, visible, depth, colors = project(session.params, camera)
            args = (xy, radii, visible, depth, height, width)
            old, new = legacy_plan(*args), corrected_plan(*args)
            expected_old, expected_new, expected_offsets, counts = footprint_reference(
                np, *(np.asarray(x) for x in args[:4]), height, width)
            old_capture = np.array_equal(old[0], data["ids"]) and np.array_equal(old[1], data["offsets"])
            expected = (
                np.array_equal(old[0], expected_old) and np.array_equal(new[0], expected_new) and
                np.array_equal(new[1], expected_offsets) and np.array_equal(old[1], expected_offsets)
            )
            opacity = mx.sigmoid(session.params["opacities"])
            conics = inverse(covariance)
            background = mx.zeros((3,), dtype=mx.float32)
            rgb = [
                np.asarray(composite(xy, conics, opacity, colors, *plan, background, height, width, TILE))
                for plan in (old, new)
            ]
            equal_rgb = rgb[0].tobytes() == rgb[1].tobytes() == data["rgb"].tobytes()
            lists_equal = np.array_equal(old[0], new[0]) and np.array_equal(old[1], new[1])
            reports.append(dict(case=case, checkpoint_sha256=checkpoint_sha, capture_sha256=capture_sha,
                                old_capture_match=bool(old_capture), corrected_order_matches_reference=bool(expected),
                                planner_lists_equal=bool(lists_equal), captured_rgb_bitwise=equal_rgb,
                                interaction_counts=counts,
                                passed=bool(old_capture and expected and lists_equal and equal_rgb
                                            and counts["saturated_interactions"] == 0)))
    return reports


def worker(args):
    require_inherited_lease()
    job = json.loads(args.worker)
    check(job in jobs(STAGE), "Unexpected tile key probe")
    wheels = json.loads((args.out.parent / "wheel_cache_manifest.json").read_text())
    check(wheels == json.loads((CONTROL / "wheels.json").read_text()), "Isolated wheels differ")
    sys.path.insert(0, str(ROOT))
    import mlx.core as mx
    import numpy as np

    mx.set_cache_limit(6 * 2**30)
    try:
        before = resource(mx)
        synthetic_result = probe_synthetic(mx, np)
        middle = resource(mx)
        retained = probe_retained(mx, np)
        after = resource(mx)
    finally:
        sleep(4)
    qualified = (
        synthetic_result["cap_pass"] and synthetic_result["empty_pass"] and
        all(r["passed"] for r in synthetic_result["rows"] + retained)
    )
    result = dict(synthetic=synthetic_result, retained=retained, contract_pass=qualified,
                  resources=[before, middle, after])
    payload = json.dumps(result, sort_keys=True, allow_nan=False).encode()
    write_report(args.out, dict(status="PASS", job=job, invariants=invariants(), runtime=metadata(),
                                dependency_inventory_sha=hash_inventory(inventory()), result=result,
                                output_checksums=dict(metrics=hashlib.sha256(payload).hexdigest())))


def summarize(rows, phase):
    result, = indexed(rows, jobs(phase)).values()
    return dict(qualified=result["result"]["contract_pass"])


if __name__ == "__main__":
    args = parser().parse_args()
    if args.worker:
        sys.exit(worker(args))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    sys.exit(campaign(args, STAGE, Path(__file__).name, jobs, summarize, (
        *SOURCES, "run_phase295_control.py", "run_phase297_replay.py", "run_phase299_shape_probe.py",
        "run_phase181_matched_capacity.py", "phase291_320/wheels.json", "phase291_320/control_pins.json",
        "phase291_320/PHASE322_TILE_KEY_CONTRACT.md", "../../../../mlx_gs/training/bounded_tiles_keyfix.py",
        "../../../../mlx_gs/training/gradient_reference.py",
    )))
