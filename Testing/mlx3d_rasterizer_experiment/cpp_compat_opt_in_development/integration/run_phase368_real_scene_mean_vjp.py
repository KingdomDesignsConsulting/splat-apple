"""Guard isolated reduced-pullback diagnostics on two frozen trained-scene witnesses."""
from hashlib import sha256
import json
import os
from pathlib import Path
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
from qualification_common import HERE, ROOT, digest, invariants, inventory, metadata, write_report
from run_phase164_dense import parser
from run_phase231_foundation import campaign
from run_phase297_replay import check, resource
from run_phase334_kitchen_final import GPU_CEILING, shared_admission
from run_phase363_reduced_mean_vjp import CACHE_LIMIT, LIVE_CACHE_LIMIT, expected_mask, pack

sys.path.insert(0, str(HERE / "phase291_320"))
from audit_phase364_conditioning import SCENES, authenticate
from phase363_reduced_mean_metal import kernel
from phase367_directional_mean_metal import FACTOR_SIZE, factors, tile
from phase368_mean_vjp_reference import (
    FIELDS, PROJECTED, gradient_reference, mean_reference, projected_reference, signed_cotangent, tile_pixels, witness_tiles,
)

STAGE = "368"
SEED = 368
CENSUS = HERE / "phase291_320/phase364_conditioning_readback.json"
CENSUS_SHA = "a4b1bff25e717903b3a8b43c113b691d46ef574624b400966340749be461a251"
ROWS = {"kitchen": (49, 713, 880), "room": (138, 298, 310)}
FROZEN_SOURCES = {
    "phase291_320/audit_phase364_conditioning.py": "e642b0f07ea929e3a04939a1c161c1c82c5ddff80766cc68a089aee4a9542480",
    "phase291_320/phase363_reduced_mean_metal.py": "4ad9a49c05f8a5a9c27e4aaf49188127d8fd3afe0ba0e28502bc832e4bfdf2e1",
    "phase291_320/phase367_directional_mean_metal.py": "acfc4f5d865829412b2ec7f5e7ddcb52166f2a7532447aa559973ab135f5daba",
    "run_phase363_reduced_mean_vjp.py": "faa1a22277064bf333bdbd84e130152215862bb7a4c7f9d3633d7161c0ff00a9",
    "../../../../mlx_gs/training/deterministic_shape.py": "0ceb8f9c25150b72c201eaa57bddc5960389433509c4f47c256bec7d6b9cbbba",
    "../../../../mlx_gs/training/deterministic_shape_keyfix.py": "b942cade1fc892b457fc89207cb417cc775086f3dc0cde291fd70f0c61ca9f46",
    "../../../../mlx_gs/training/bounded_tiles_keyfix.py": "29d822554ad77d976fac69d6976c205343a2f79d671ab344246fcbef2e2a9131",
    "../../../../mlx_gs/training/differentiable.py": "28a3ac14f021ab7f5d15419accf83df55a56e6741dd0774840e576408c6115a6",
}
PATHS = {
    "kitchen": (
        "phase345-prepared-streams/fixtures/kitchen-v3.json",
        "phase341-streamed-kitchen-20261209-163521/prepared",
        "phase353-full-budget-restart-20261209-170432_artifacts/real_full-budget_4096x640x480_0_reference.private/model.splat",
        "phase331-kitchen-inputs-20261209-131213/protocol.json",
    ),
    "room": (
        "phase358-portable-room-20261209-170635/packed/descriptor.json",
        "phase358-portable-room-20261209-170635/packed/prepared",
        "phase358-room-reliability-20261209-171026_artifacts/real_portable-room_4096x384x256_0_reference.private/model.splat",
        "phase358-portable-room-20261209-170635/protocol.json",
    ),
}


def inputs(scene):
    base = Path(os.environ["PHASE368_INPUT_ROOT"]).resolve(strict=True)
    descriptor, storage, checkpoint, protocol = (base / member for member in PATHS[scene])
    check(digest(CENSUS) == CENSUS_SHA, "Frozen score-free census selection differs")
    spec = SCENES[scene]
    selected = json.loads(CENSUS.read_bytes())["scenes"][scene]["selected_real_validation_case"]
    check((selected["view_index"], selected["array_row"], selected["gaussian_id"]) == ROWS[scene] and
          selected["camera"]["role"] == "train" and selected["trained_checkpoint_sha256"] == spec["checkpoint"],
          "Unexpected selected row, view, role or checkpoint")
    return spec, selected, descriptor, storage, checkpoint, protocol


def jobs(stage):
    check(stage == STAGE and GPU_CEILING == 15 and all(
        digest(HERE / path) == expected for path, expected in FROZEN_SOURCES.items()),
        "Unexpected Phase 368 admission or pinned source")
    output = []
    for block, scene in enumerate(ROWS):
        spec, selection, *_ = inputs(scene)
        output.append(dict(stage=stage, kind="real", workload=scene, density="4096x" + "x".join(map(str, spec["size"])),
                           mode="frozen-real-witness", block=block, seed=SEED, gpu_ceiling=GPU_CEILING,
                           descriptor_sha256=spec["descriptor"], checkpoint_sha256=spec["checkpoint"],
                           target_sha256=selection["authenticated_target_frame"]["sha256"],
                           view_index=selection["view_index"], gaussian_row=selection["array_row"],
                           gaussian_id=selection["gaussian_id"]))
    return output


def compare(observed, expected):
    value = gradient_reference.compare(observed.astype(np.float64), expected, 8e-6, 3e-4)
    return dict(**value, native=observed.tolist(), reference=expected.tolist())


def binding(scene):
    spec, choice, descriptor, storage, checkpoint, protocol = inputs(scene)
    geom, arrays, sampler, manifest, _, target_index = authenticate(spec, descriptor, storage, checkpoint, protocol)
    view, row, stable = ROWS[scene]
    target = choice["authenticated_target_frame"]
    check(int(arrays["ids"][row]) == stable and manifest["views"][view] == choice["camera"] and
          target["sha256"] == target_index[view*32:(view+1)*32].hex() and
          (target["shard"], target["slot"]) == divmod(view, 16), "Frozen stable row or target index differs")
    return spec, choice, descriptor, storage, geom, arrays, sampler


def directional_probe(mx, factor_probe, tile_probe, operands, packed_operands, width, height, tiles,
                      layout, edges, row, upstream):
    frames, = factor_probe(inputs=packed_operands, output_shapes=[(4096, FACTOR_SIZE)], output_dtypes=[mx.float32],
                           grid=(4096, 1, 1), threadgroup=(64, 1, 1))
    mask = np.asarray(frames[:, 0])
    frame = frames[row]
    total = np.zeros(4, dtype=np.float32)
    lanes, observed_tiles, summaries = [], [], []
    for index in tiles:
        start, stop = edges[index:index+2]
        slot, = np.flatnonzero(layout[start:stop] == row)
        spec = mx.array([width, height, int(index), row, int(start + slot)], dtype=mx.uint32)
        summary, records = tile_probe(
            inputs=[*operands, upstream, frame, spec], output_shapes=[(4,), (256, 7)],
            output_dtypes=[mx.float32, mx.float32], grid=(256, 1, 1), threadgroup=(256, 1, 1))
        vals = np.asarray(summary)
        per_lane = np.asarray(records)
        check(np.isfinite(vals).all() and np.isfinite(per_lane).all() and
              np.all((per_lane[:, 3] == 0) | (per_lane[:, 3] == 1)) and
              int(per_lane[:, 3].sum()) == int(vals[3]), "Invalid native tile directional capture")
        yy, xx = tile_pixels(index, width, height)
        inside = (yy.ravel() % 16)*16 + xx.ravel() % 16
        check(np.count_nonzero(per_lane[:, 3]) == np.count_nonzero(per_lane[inside, 3]),
              "Out-of-image lane marked active")
        total += vals
        summaries.append(vals)
        lanes.append(per_lane)
        observed_tiles.append(per_lane[inside, 3].astype(bool))
    return total, np.stack(summaries), np.stack(lanes), np.concatenate(observed_tiles), mask


def diagnostic(mx, directory, scene):
    from mlx_gs.prepared_train_streamed import open_prepared
    from mlx_gs.renderer.projected_metal import HEADER as ALPHA_HEADER, kernels
    from mlx_gs.training.bounded_tiles_keyfix import tile_plan
    from mlx_gs.training.deterministic_shape import _backward
    from mlx_gs.training.deterministic_shape_keyfix import render
    from mlx_gs.training.differentiable import inverse, project
    from mlx_gs.training.separable_loss import loss_for

    spec, choice, descriptor, storage, geometry, arrays, sampler = binding(scene)
    view_index, row, stable = ROWS[scene]
    with open_prepared(descriptor, spec["descriptor"], storage) as (metadata, prepared):
        check(metadata["views"][view_index] == choice["camera"], "Prepared camera role or identity differs")
        frame = prepared["targets"][view_index]
    target_sha = sha256(frame.tobytes()).hexdigest()
    check(target_sha == choice["authenticated_target_frame"]["sha256"], "Authenticated packed RGB bytes differ")
    target = mx.array(frame.astype(np.float32) / np.float32(255))
    width, height = spec["size"]
    pose = geometry["W2C"][view_index]
    intrinsics = geometry["intrinsics"][view_index]
    view = SimpleNamespace(W=width, H=height, W2C=mx.array(pose), fx=float(intrinsics[0]), fy=float(intrinsics[1]),
                           cx=float(intrinsics[2]), cy=float(intrinsics[3]))
    values = [arrays["parameter_" + name] for name in FIELDS]
    params = dict(zip(FIELDS, map(mx.array, values), strict=True))
    means, covariance, radius, visible, depths, color = project(params, view)
    check(bool((mx.all((mx.abs(means) + radius[:, None]) / 16 < 2**31)
          & mx.all(mx.isfinite(covariance)) & mx.all(mx.isfinite(depths))).item()),
          "Native witness view has unbounded geometry")
    conics, opacity = inverse(covariance), mx.sigmoid(params["opacities"])
    check(bool(mx.all(mx.isfinite(conics)).item()), "Nonfinite native conic")
    ids, offsets = tile_plan(means, radius, visible, depths, height, width)
    check(0 < ids.size <= 2_000_000, "Native planner escaped the fixed interaction budget")
    draw_spec = mx.array([width, height, 16], dtype=mx.uint32)
    determinant = covariance[:, 0, 0]*covariance[:, 1, 1] - covariance[:, 0, 1]*covariance[:, 1, 0]
    clamped = visible & (determinant <= 1e-6)
    exported = dict(means=np.asarray(means), conics=np.asarray(conics), opacities=np.asarray(opacity),
                    colors=np.asarray(color), covariance=np.asarray(covariance), depths=np.asarray(depths),
                    clamped=np.asarray(clamped), ids=np.asarray(ids), offsets=np.asarray(offsets),
                    pose=pose, intrinsics=intrinsics, stable_ids=arrays["ids"])
    fixed = tuple(exported[key] for key in PROJECTED)
    layout, edges = exported["ids"], exported["offsets"]
    tiles = witness_tiles(layout, edges, row)
    preceding = sum(int(np.flatnonzero(layout[edges[t]:edges[t+1]] == row)[0]) for t in tiles)
    check(len(tiles) <= 64, "Expected bounded witness support for CPU reference")
    signed = signed_cotangent(layout, edges, row, width, height, SEED)
    reference_values = [value.astype(np.float64) for value in values]
    pure = gradient_reference.project(reference_values, pose.astype(np.float64), intrinsics.astype(np.float64))
    bright = kernels()[0](inputs=[means, conics, opacity, color, ids, offsets,
                                 mx.zeros((3,), dtype=mx.float32), draw_spec],
                          output_shapes=[(height, width, 3)], output_dtypes=[mx.float32],
                          grid=(width*height, 1, 1), threadgroup=(128, 1, 1))[0]
    loss = loss_for(bright, target)
    loss_cotangent = mx.grad(lambda image: loss_for(image, target))(bright)
    pure_memberships_differ = 0
    outcomes = {}
    probe = kernel(mx)
    factor_probe, tile_probe = factors(mx), tile(mx, ALPHA_HEADER)
    for name, upstream in (("loss", loss_cotangent), ("signed", mx.array(signed))):
        def draw(*arguments):
            return render(dict(zip(FIELDS, arguments, strict=True)), view)

        (image,), gradients = mx.vjp(draw, list(params.values()), [upstream])
        reduced = _backward((means, conics, opacity, color, params["scales"], params["quaternions"]),
                            upstream, params, view, ids, offsets, draw_spec, clamped)
        check(np.asarray(image).tobytes() == np.asarray(bright).tobytes(),
              "Frozen projected forward differs from existing corrected renderer")
        exported[f"{name}_upstream"] = np.asarray(upstream)
        exported[f"{name}_projected_means"] = np.asarray(reduced[0])
        exported[f"{name}_projected_conics"] = np.asarray(reduced[1])
        exported[f"{name}_original_world_means"] = np.asarray(gradients[0])
        packed = pack(fixed[0], exported["depths"], exported["covariance"], values[1], values[2],
                      exported[f"{name}_projected_means"], exported[f"{name}_projected_conics"],
                      exported[f"{name}_original_world_means"], exported["clamped"])
        mask = expected_mask(packed)
        args = [mx.array(packed), mx.array(np.r_[pose.ravel(), intrinsics].astype(np.float32)),
                mx.array([len(packed)], dtype=mx.uint32)]
        tick = perf_counter()
        result, = probe(inputs=args, output_shapes=[(len(packed), 4)], output_dtypes=[mx.float32],
                        grid=(len(packed), 1, 1), threadgroup=(64, 1, 1))
        mx.eval(result)
        elapsed = perf_counter() - tick
        observed = np.array(result)
        check(observed.shape == (4096, 4) and observed.dtype == np.float32 and np.isfinite(observed).all(),
              "Invalid reduced-pullback output")
        exported[f"{name}_candidate"] = observed
        bypass = observed[~mask, :3].tobytes() == packed[~mask, 20:23].tobytes()
        matching_mask = observed[:, 3].tobytes() == mask.astype(np.float32).tobytes()
        anchor = (exported[f"{name}_projected_means"][row], exported[f"{name}_projected_conics"][row],
                  np.zeros(1), np.zeros(3))
        native, active, native_layers = projected_reference(fixed, layout, edges, row, exported[f"{name}_upstream"])
        pure_projection, pure_active, pure_layers = projected_reference(
            pure, layout, edges, row, exported[f"{name}_upstream"])
        stage, fd_stage = mean_reference(values, row, pose, intrinsics, anchor)
        fixed_full, fd_full = mean_reference(values, row, pose, intrinsics, native)
        pure_full, fd_pure = mean_reference(values, row, pose, intrinsics, pure_projection)
        stage_outcome = compare(observed[row, :3], stage)
        full_outcome = compare(observed[row, :3], fixed_full)
        layer_differences = int(np.count_nonzero(native_layers != pure_layers))
        pure_memberships_differ += layer_differences
        outcomes[name] = dict(stage_local=stage_outcome, fixed_native_forward_product=full_outcome,
                              pure_fp64_projection_product=compare(observed[row, :3], pure_full),
                              convergence=dict(stage=fd_stage, fixed=fd_full, pure=fd_pure),
                              old_stage_local=compare(packed[row, 20:23], stage),
                              scheduled_witness_selected=bool(mask[row] and observed[row, 3]),
                              exact_unselected=bypass, exact_native_eligibility=matching_mask,
                              native_selected_rows=np.flatnonzero(observed[:, 3]).tolist(),
                              fixed_active_pixels=int(active.sum()), pure_active_pixels=int(pure_active.sum()),
                              branch_difference_count=layer_differences, probe_eval_seconds=elapsed)
        start_tick = perf_counter()
        directional, summaries, lanes, flags, factor_mask = directional_probe(
            mx, factor_probe, tile_probe, [means, conics, opacity, color, ids, offsets],
            args, width, height, tiles, layout, edges, row, upstream)
        direction_time = perf_counter() - start_tick
        changed = packed[:, 20:23].copy()
        if factor_mask[row]:
            changed[row] = directional[:3]
        keep = np.arange(4096) != row
        directional_bypass = changed[keep].tobytes() == packed[keep, 20:23].tobytes()
        active_alpha_check = bool(np.all(lanes[:, :, 4][lanes[:, :, 3].astype(bool)] >= np.float32(1/255)))
        exported[f"{name}_directional_lanes"] = lanes
        exported[f"{name}_directional_tile_summaries"] = summaries
        exported[f"{name}_directional_world_means"] = changed
        exported[f"{name}_directional"] = directional
        exported[f"{name}_directional_mask"] = factor_mask
        outcomes[name]["directional"] = dict(
            fixed_native_forward_product=compare(changed[row], fixed_full),
            pure_fp64_projection_product=compare(changed[row], pure_full),
            alpha_cutoff_passed=active_alpha_check, native_active_pixels=int(flags.sum()),
            fixed_reference_branch_difference_count=int(np.count_nonzero(flags != active)),
            scheduled_witness_selected=bool(mask[row] and factor_mask[row]),
            exact_nonwitness=directional_bypass,
            exact_native_eligibility=factor_mask.tobytes() == mask.astype(np.float32).tobytes(),
            tile_order="ascending_native_tile_and_interaction_order", probe_eval_seconds=direction_time)
        check(mx.get_active_memory() + mx.get_cache_memory() <= LIVE_CACHE_LIMIT, "Native memory cap exceeded")
    archive = directory / f"phase368_{scene}_native.npz"
    check(all(np.isfinite(value).all() for value in exported.values()), "Nonfinite value in native-private capture")
    with archive.open("xb") as stream:
        np.savez(stream, **exported)
    qualified = all(r["stage_local"]["passed"] and r["fixed_native_forward_product"]["passed"] and
                    r["convergence"]["stage"]["passed"] and r["convergence"]["fixed"]["passed"] and
                    r["scheduled_witness_selected"] and r["exact_unselected"] and r["exact_native_eligibility"]
                    for r in outcomes.values())
    directional_qualified = all(
        r["convergence"]["fixed"]["passed"] and r["directional"]["fixed_native_forward_product"]["passed"] and
        r["directional"]["alpha_cutoff_passed"] and r["directional"]["fixed_reference_branch_difference_count"] == 0 and
        r["directional"]["scheduled_witness_selected"] and r["directional"]["exact_nonwitness"] and
        r["directional"]["exact_native_eligibility"] for r in outcomes.values()
    )
    return dict(scene=scene, view_index=view_index, row=row, stable_id=stable, sampler_sha256=sampler,
                target_frame_sha256=target_sha, cases=outcomes, fixed_native_forward_reduced_gate=qualified,
                fixed_native_forward_directional_gate=directional_qualified,
                actual_interactions=ids.size, witness_tiles=tiles.tolist(), prefix_membership_count=preceding,
                native_outputs_sha256=digest(archive), pure_fp64_branch_difference_count=pure_memberships_differ,
                train_target_reads=1, raw_source_image_reads=0, dev_reads=0, final_reads=0,
                optimizer_updates=0, corrected_forward_unchanged=True, native_loss=float(loss.item()))


def worker(args):
    require_inherited_lease()
    job = json.loads(args.worker)
    check(job in jobs(STAGE), "Unexpected Phase 368 native job")
    expected = json.loads((HERE / "phase291_320/wheels.json").read_bytes())
    actual = json.loads((args.out.parent / "wheel_cache_manifest.json").read_bytes())
    check(actual == expected and not actual["missing"], "Unexpected probe dependencies")
    import mlx.core as mx

    mx.set_cache_limit(CACHE_LIMIT)
    before = resource(mx)
    try:
        with mx.stream(mx.gpu):
            result = diagnostic(mx, args.out.parent, job["workload"])
        result["resources"] = [before, resource(mx)]
    finally:
        sleep(4)
    write_report(args.out, dict(status="PASS", job=job, invariants=invariants(), runtime=metadata(),
                                dependency_inventory_sha=hash_inventory(inventory()), result=result,
                                output_checksums={"native_outputs": result["native_outputs_sha256"]}))
    return 0


def summarize(rows, stage):
    records = [entry["result"] for entry in indexed(rows, jobs(stage)).values()]
    return dict(cases=records,
                reduced_passed_all_real_witnesses=all(r["fixed_native_forward_reduced_gate"] for r in records),
                directional_passed_all_real_witnesses=all(r["fixed_native_forward_directional_gate"] for r in records),
                train_target_reads=sum(r["train_target_reads"] for r in records), dev_reads=0, final_reads=0)


def main():
    cli = parser()
    cli.add_argument("--cpu-preflight", action="store_true")
    args = cli.parse_args()
    if args.worker:
        return worker(args)
    if args.cpu_preflight:
        checked = {}
        for case, (view, row, stable) in ROWS.items():
            spec, choice, _, _, geometry, arrays, sampler = binding(case)
            checked[case] = dict(view_index=view, row=row, stable_id=stable, image_size=spec["size"],
                                 covered_geometry_views=len(geometry["W2C"]), checkpoint_rows=len(arrays["ids"]),
                                 sampler_sha256=sampler, witness_selection=choice)
        write_report(args.out, dict(status="PASS", jobs=jobs(STAGE), scenes=checked, target_pixel_reads=0))
        return 0
    check(args.resume_from is None and args.stop_after is None, "Both real scene probes must run fresh")
    sources = (
        "phase291_320/phase364_conditioning_readback.json", "phase291_320/audit_phase364_conditioning.py",
        "phase291_320/phase368_mean_vjp_reference.py", "phase291_320/phase363_reduced_mean_metal.py",
        "phase291_320/phase367_directional_mean_metal.py",
        "phase291_320/PHASE368_REAL_SCENE_MEAN_VJP_CONTRACT.md", "phase291_320/phase353_full_budget_readback.json",
        "phase291_320/phase341_streamed_fixture_readback.json", "phase291_320/phase358_room_cpu_readback.json",
        "phase291_320/phase358_room_native_readback.json", "phase291_320/wheels.json",
        "phase291_320/phase362_reduced_mean_pullback.py", "run_phase363_reduced_mean_vjp.py",
        "run_phase334_kitchen_final.py", "freeze_phase334_kitchen_scoring.py",
        "../../../../mlx_gs/training/deterministic_shape.py", "../../../../mlx_gs/training/deterministic_shape_keyfix.py",
        "../../../../mlx_gs/training/bounded_tiles_keyfix.py", "../../../../mlx_gs/training/differentiable.py",
        "../../../../mlx_gs/training/gradient_reference.py", "../../../../mlx_gs/training/separable_loss.py",
        "../../../../mlx_gs/prepared_train_streamed.py", "../../../../mlx_gs/prepared_train.py",
        "../../../../mlx_gs/renderer/projected_metal.py", "../../../../mlx_gs/renderer/projection.py",
    )
    with (patch.object(admission, "CEILING", GPU_CEILING),
          patch.object(training_lease, "stable_gate", shared_admission)):
        return campaign(args, STAGE, Path(__file__).name, jobs, summarize, sources)


if __name__ == "__main__":
    sys.exit(main())
