"""Verify the integrated v4 derivative on retained native Kitchen and Room inputs."""
import json
import os
from pathlib import Path
import sys
from time import sleep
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
from run_phase363_reduced_mean_vjp import CACHE_LIMIT, LIVE_CACHE_LIMIT, expected_mask, pack
from run_phase368_real_scene_mean_vjp import binding, compare, ROWS
from phase368_mean_vjp_reference import (
    FIELDS, PROJECTED, gradient_reference, mean_reference, projected_reference, witness_tiles,
)

STAGE = "375"
READBACK = "phase291_320/phase368_real_scene_mean_vjp_readback.json"
CAPTURES = {
    "kitchen": "09b30d3bf1bc0d7b7b9ab6b5f59804995c7bceaf043e941e82d24933c11de1a8",
    "room": "712466a6e91eb519dc0dd031b57ac33c859c7be8225a5ca96d38b7a36afffe5a",
}
SELECTED = {"kitchen": [713], "room": [298, 2209]}
PINS = {
    READBACK: "b66960b0a417fe0afc5dca8e225829c53ae7e0f1308c982f6e3f8e69479d93ef",
    "phase291_320/phase375_cpu_preflight.json": "7a77928b9995ea53a89d88efa610b9be88c6231e8c1f7acb5a487477820ee2ab",
    "phase291_320/phase368_mean_vjp_reference.py": "c2d4c18de36798af4503990d29fd7c95921616a61f81dd0b6a2f0ae82f2a5d94",
    "run_phase363_reduced_mean_vjp.py": "faa1a22277064bf333bdbd84e130152215862bb7a4c7f9d3633d7161c0ff00a9",
    "run_phase368_real_scene_mean_vjp.py": "b12ab946801c145b942ea2da9a59c472490f592feebf27584eb27af05885a0dc",
    "../../../../mlx_gs/training/directional_mean.py": "d3e443afb98b6f630ec1416ba0b8cbe95ccf67740fc0bb259c5890ae64ff817b",
    "../../../../mlx_gs/training/deterministic_shape_keyfix.py": "f7e5efa839d321cc8c3ae2bad39e034f1a23caf83b8a08a58e3c211920ba6e5d",
    "../../../../mlx_gs/training/deterministic_shape_directional.py": "867ba7b492ca1bc65e569dcf6983a47245bdd7fc757598f40994c6e009209ef6",
}


def capture_path(scene):
    path = Path(os.environ["PHASE375_CAPTURE_ROOT"]).resolve(strict=True) / f"phase368_{scene}_native.npz"
    check(path.stat().st_size < 20*2**20 and digest(path) == CAPTURES[scene], "Retained Phase 368 capture differs")
    return path


def jobs(stage):
    check(stage == STAGE and GPU_CEILING == 15 and all(digest(HERE / path) == expected
          for path, expected in PINS.items()), "Unexpected Phase 375 source or admission")
    return [dict(stage=stage, kind="real", workload=scene, density="4096-native-rows", block=index,
                 mode="integrated-v3-v4-cotangent-pair", seed=368, gpu_ceiling=GPU_CEILING,
                 capture_sha256=digest(capture_path(scene)), rows=SELECTED[scene])
            for index, scene in enumerate(CAPTURES)]


def inputs(scene, native):
    spec, _, _, _, geometry, state, _ = binding(scene)
    view_index, _, _ = ROWS[scene]
    pose, intrinsics = native["pose"], native["intrinsics"]
    width, height = spec["size"]
    check(pose.tobytes() == geometry["W2C"][view_index].tobytes() and
          intrinsics.tobytes() == geometry["intrinsics"][view_index].tobytes() and
          native["stable_ids"].tobytes() == state["ids"].tobytes() and
          all(native[f"{name}_upstream"].shape == (height, width, 3) for name in ("loss", "signed")),
          "Archived camera, stable population or cotangent differs")
    values = [state[f"parameter_{field}"] for field in FIELDS]
    return width, height, pose, intrinsics, values


def cpu_mask(native, values, kind):
    packed = pack(native["means"], native["depths"], native["covariance"], values[1], values[2],
                  native[f"{kind}_projected_means"], native[f"{kind}_projected_conics"],
                  native[f"{kind}_original_world_means"], native["clamped"])
    return expected_mask(packed)


def world_vjp(mx, render, params, view, cotangent, *, directional):
    def rgb(*arguments):
        return render(dict(zip(FIELDS, arguments, strict=True)), view, directional=directional)

    (image,), gradients = mx.vjp(rgb, params, [cotangent])
    mx.eval(image, gradients)
    return np.asarray(image), tuple(np.asarray(array) for array in gradients)


def safe_compare(native, reference):
    if not (np.isfinite(native).all() and np.isfinite(reference).all()):
        return dict(passed=False, reason="nonfinite_selected_gradient_or_reference")
    return compare(native, reference)


def directional_arguments_match(arguments, capture, kind):
    projected, cotangent, _, ids, offsets, covariance, depths, clamped = arguments
    actual = (*projected[:4], cotangent, ids, offsets, covariance, depths, clamped)
    fields = (*PROJECTED, f"{kind}_upstream", "ids", "offsets", "covariance", "depths", "clamped")
    return all(np.asarray(left).tobytes() == capture[right].tobytes()
               for left, right in zip(actual, fields, strict=True))


def diagnostic(mx, directory, scene):
    from mlx_gs.training import directional_mean
    from mlx_gs.training.bounded_tiles_keyfix import tile_plan
    from mlx_gs.training.deterministic_shape_keyfix import render
    from mlx_gs.training.differentiable import inverse, project

    with np.load(capture_path(scene), allow_pickle=False) as native:
        width, height, pose, intrinsics, values = inputs(scene, native)
        view = SimpleNamespace(W=width, H=height, W2C=mx.array(pose), fx=float(intrinsics[0]),
                               fy=float(intrinsics[1]), cx=float(intrinsics[2]), cy=float(intrinsics[3]))
        params = list(map(mx.array, values))
        means, cov, radii, visible, depths, colors = project(dict(zip(FIELDS, params, strict=True)), view)
        ids, offsets = tile_plan(means, radii, visible, depths, height, width)
        check(0 < ids.size <= 2_000_000, "Planner exceeded the native cap")
        projected = (means, inverse(cov), mx.sigmoid(params[3]), colors)
        current = (*projected, cov, depths, ids, offsets)
        captured = (*PROJECTED, "covariance", "depths", "ids", "offsets")
        exact_geometry = all(np.asarray(lhs).tobytes() == native[rhs].tobytes()
                             for lhs, rhs in zip(current, captured, strict=True))
        pure = gradient_reference.project([v.astype(np.float64) for v in values],
                                          pose.astype(np.float64), intrinsics.astype(np.float64))
        fixed = tuple(native[field] for field in PROJECTED)
        native_ids, native_offsets = native["ids"], native["offsets"]
        archive = {f"actual_{key}": np.asarray(value) for key, value in zip(captured, current, strict=True)}
        cases = {}
        real_pullback = directional_mean.pullback
        for kind in ("loss", "signed"):
            upstream = native[f"{kind}_upstream"]
            cota = mx.array(upstream)
            baseline_image, baseline = world_vjp(mx, render, params, view, cota, directional=False)
            calls = []

            def record(*args, **kwargs):
                result = real_pullback(*args, **kwargs)
                calls.append((args, result))
                return result

            with patch.object(directional_mean, "pullback", side_effect=record):
                candidate_image, candidate = world_vjp(mx, render, params, view, cota, directional=True)
            expected = cpu_mask(native, values, kind)
            if len(calls) == 1:
                arguments, result = calls[0]
                selected, direct = map(np.asarray, result)
                exact_arguments = directional_arguments_match(arguments, native, kind)
            else:
                selected, direct = np.zeros(4096, bool), np.zeros((4096, 3), np.float32)
                exact_arguments = False
            selected_rows = np.flatnonzero(selected).tolist()
            exact_mask = selected.tobytes() == expected.tobytes() and selected_rows == SELECTED[scene]
            exact_forward = baseline_image.tobytes() == candidate_image.tobytes()
            exact_other = {f: l.tobytes() == r.tobytes() for f, l, r in zip(FIELDS[1:], baseline[1:], candidate[1:], strict=True)}
            exact_unselected = baseline[0][~selected].tobytes() == candidate[0][~selected].tobytes()
            exact_direct = candidate[0][selected].tobytes() == direct[selected].tobytes()
            exact_baseline = baseline[0].tobytes() == native[f"{kind}_original_world_means"].tobytes()
            checks = {}
            bounded_rows = [row for row in selected_rows if row in SELECTED[scene]]
            for row in bounded_rows:
                native_gradient, native_active, native_layers = projected_reference(
                    fixed, native_ids, native_offsets, row, upstream)
                pure_gradient, pure_active, pure_layers = projected_reference(
                    pure, native_ids, native_offsets, row, upstream)
                reference, convergence = mean_reference(values, row, pose, intrinsics, native_gradient)
                ideal, ideal_convergence = mean_reference(values, row, pose, intrinsics, pure_gradient)
                checks[str(row)] = dict(
                    stable_id=int(native["stable_ids"][row]),
                    witness_tiles=witness_tiles(native_ids, native_offsets, row).tolist(),
                    native_active_pixels=int(native_active.sum()), pure_active_pixels=int(pure_active.sum()),
                    fp64_changed_branches=int(np.count_nonzero(native_layers != pure_layers)),
                    fixed_native=safe_compare(candidate[0][row], reference),
                    original_fixed_native=safe_compare(baseline[0][row], reference),
                    pure_fp64=safe_compare(candidate[0][row], ideal),
                    fd_convergence=convergence, pure_fd_convergence=ideal_convergence,
                )
            evidence = dict(pullback_calls=len(calls), selected_rows=selected_rows, selected=checks,
                            exact_mask=exact_mask, exact_forward=exact_forward, exact_nonmean_fields=exact_other,
                            exact_retained_directional_arguments=exact_arguments,
                            exact_unselected_means=exact_unselected, exact_selected_direct_means=exact_direct,
                            exact_retained_v3_means=exact_baseline, scored_expected_rows=bounded_rows)
            evidence["accepted"] = (len(calls) == 1 and exact_mask and exact_forward and exact_unselected and exact_arguments and
                                    exact_direct and exact_baseline and all(exact_other.values()) and
                                    all(v["fixed_native"]["passed"] and v["fd_convergence"]["passed"] for v in checks.values()))
            cases[kind] = evidence
            for role, gradients in (("v3", baseline), ("v4", candidate)):
                for field, array in zip(FIELDS, gradients, strict=True):
                    archive[f"{kind}_{role}_{field}"] = array
            archive[f"{kind}_mask"], archive[f"{kind}_direct"] = selected, direct
            archive[f"{kind}_v3_rgb"], archive[f"{kind}_v4_rgb"] = baseline_image, candidate_image
            check(mx.get_active_memory() + mx.get_cache_memory() <= LIVE_CACHE_LIMIT, "Integrated test hit memory cap")
        path = directory / f"phase375_{scene}_integrated_vjp.npz"
        with path.open("xb") as stream:
            np.savez(stream, **archive)
    return dict(scene=scene, exact_retained_projection_and_list=exact_geometry, interactions=int(ids.size),
                cases=cases, accepted=exact_geometry and all(evidence["accepted"] for evidence in cases.values()),
                outputs_sha256=digest(path), prepared_target_pixel_reads=0, raw_source_image_reads=0,
                dev_reads=0, final_reads=0, optimizer_updates=0)


def worker(args):
    require_inherited_lease()
    job = json.loads(args.worker)
    check(job in jobs(STAGE), "Unexpected Phase 375 worker")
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
                                output_checksums={"native_outputs": result["outputs_sha256"]}))
    return 0


def summarize(rows, stage):
    cases = [item["result"] for item in indexed(rows, jobs(stage)).values()]
    return dict(cases=cases, integrated_robustness_gate=all(case["accepted"] for case in cases), image_pixel_reads=0)


def main():
    cli = parser()
    cli.add_argument("--cpu-preflight", action="store_true")
    args = cli.parse_args()
    if args.worker:
        return worker(args)
    if args.cpu_preflight:
        checked = {}
        for scene in CAPTURES:
            with np.load(capture_path(scene), allow_pickle=False) as native:
                *_, values = inputs(scene, native)
                selected = np.flatnonzero(cpu_mask(native, values, "loss")).tolist()
                check(selected == SELECTED[scene], "Retained mask differs from predeclared rows")
                checked[scene] = {}
                for row in selected:
                    projected = tuple(native[field] for field in PROJECTED)
                    row_cases = {}
                    for kind in ("loss", "signed"):
                        grad, active, _ = projected_reference(projected, native["ids"], native["offsets"], row,
                                                              native[f"{kind}_upstream"])
                        _, convergence = mean_reference(values, row, native["pose"], native["intrinsics"], grad)
                        check(convergence["passed"], "CPU preflight fixed-input world derivative did not converge")
                        row_cases[kind] = dict(fp64_active_pixels=int(active.sum()), fd_convergence=convergence)
                    checked[scene][row] = dict(tiles=witness_tiles(native["ids"], native["offsets"], row).tolist(),
                                               cases=row_cases)
        write_report(args.out, dict(status="PASS", jobs=jobs(STAGE), scenes=checked, image_pixel_reads=0))
        return 0
    check(args.resume_from is None and args.stop_after is None, "Both integrated scene probes must run fresh")
    sources = (*PINS, "phase291_320/PHASE375_INTEGRATED_DIRECTIONAL_VJP_CONTRACT.md",
               "phase291_320/audit_phase364_conditioning.py", "phase291_320/phase364_conditioning_readback.json",
               "phase291_320/phase353_full_budget_readback.json", "phase291_320/phase341_streamed_fixture_readback.json",
               "phase291_320/phase358_room_cpu_readback.json", "phase291_320/phase358_room_native_readback.json",
               "phase291_320/wheels.json", "run_phase334_kitchen_final.py",
               "../../../../mlx_gs/training/gradient_reference.py", "../../../../mlx_gs/training/bounded_tiles_keyfix.py",
               "../../../../mlx_gs/training/deterministic_shape.py", "../../../../mlx_gs/training/differentiable.py",
               "../../../../mlx_gs/renderer/projected_metal.py", "../../../../mlx_gs/renderer/projection.py")
    with (patch.object(admission, "CEILING", GPU_CEILING),
          patch.object(training_lease, "stable_gate", shared_admission)):
        return campaign(args, STAGE, Path(__file__).name, jobs, summarize, sources)


if __name__ == "__main__":
    sys.exit(main())
