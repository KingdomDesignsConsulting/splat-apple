"""Qualify an isolated, one-tile directional mean derivative in Metal."""
import json
import os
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
from qualification_common import HERE, ROOT, digest, invariants, inventory, metadata, write_report
from run_phase164_dense import parser
from run_phase231_foundation import campaign
from run_phase297_replay import check, resource
from run_phase334_kitchen_final import GPU_CEILING, shared_admission
from run_phase363_reduced_mean_vjp import control_case, expected_mask, pack

sys.path.insert(0, str(HERE / "phase291_320"))
from phase355_conditioned_inputs import FIELDS, ID, ROW, TILE
from phase367_directional_mean_metal import FACTOR_SIZE, factor_source, factors, tile
from audit_phase355_conditioned_vjp import PROJECTED, tile_derivative
from audit_phase362_mean_transport import CAPTURE_SHA, compared

STAGE = "367"
CONTRACT = "phase291_320/PHASE367_NATIVE_DIRECTIONAL_MEAN_VJP_CONTRACT.md"
P355 = "phase291_320/phase355_conditioned_vjp_readback.json"
P365 = "phase291_320/phase365_signed_product_readback.json"
P363_SHA = "8b1a266d68ee26ea2479e8ce7486976c438f803e1908ba35b5cef2f7a82def29"
PINS = {
    P355: "da3c24900b5aa7eb1dc31e93ceabae5f457161d74f1e56d416dc7b714b11d76f",
    P365: "f996930957fd15b4a4f38a1442fdca0db7d2525bc71aad475b58e0a211ae0382",
    "phase291_320/phase363_reduced_mean_metal.py": "4ad9a49c05f8a5a9c27e4aaf49188127d8fd3afe0ba0e28502bc832e4bfdf2e1",
}


def inputs():
    path = Path(os.environ["PHASE367_CAPTURE"]).resolve(strict=True)
    reduced_path = Path(os.environ["PHASE367_REDUCED_REPORT"]).resolve(strict=True)
    check(path.stat().st_size < 20 * 1024**2 and digest(path) == CAPTURE_SHA and
          digest(reduced_path) == P363_SHA and all(digest(HERE / file) == value for file, value in PINS.items()),
          "Unexpected native capture, reduced comparison or pinned source")
    reduced = json.loads(reduced_path.read_bytes())
    check(reduced["status"] == "PASS" and reduced["phase"] == "363" and reduced["executed_verified"] == 1,
          "Missing qualified native reduced comparison")
    original = json.loads((HERE / P355).read_bytes())["cases"]
    return path, original, reduced["matrix"]["cases"]


def jobs(stage):
    check(stage == STAGE and GPU_CEILING == 15, "Unexpected directional VJP phase or admission gate")
    inputs()
    return [dict(stage=stage, kind="real", workload="directional-mean-pullback", density="4096x256x192",
                 block=0, mode="one-retained-conditioned-tile", seed=355, gpu_ceiling=GPU_CEILING,
                 capture_sha256=CAPTURE_SHA, reduced_report_sha256=P363_SHA, row=ROW, stable_id=ID, tile=TILE)]


def witnesses(capture):
    offset = capture["offsets"]
    ids = capture["ids"]
    check(len(ids) <= 2_000_000 and len(offset) == 193 and offset[0] == 0 and offset[-1] == len(ids) and
          np.all(offset[1:] >= offset[:-1]) and 0 <= ids.min() and ids.max() < len(capture["depth"]) == 4096 and
          int(capture["stable_ids"][ROW]) == ID and not bool(capture["clamped"][ROW]),
          "Native list or conditioned row differs")
    matches = np.flatnonzero(ids == ROW)
    check(matches.size == 1 and offset[TILE] <= matches[0] < offset[TILE+1], "Expected one retained tile interaction")
    camera = np.r_[capture["pose"].ravel(), capture["intrinsics"]].astype(np.float32)
    packed = pack(capture["means"], capture["depth"], capture["covariance"],
                  capture["parameter_scales"], capture["parameter_quaternions"],
                  capture["deterministic_loss_projected_means"], capture["deterministic_loss_projected_conics"],
                  capture["deterministic_loss_world_means"], capture["clamped"])
    check(np.flatnonzero(expected_mask(packed)).tolist() == [ROW], "Expected only the conditioned row")
    return int(matches[0]), camera, packed


def diagnostic(mx, directory):
    from mlx_gs.renderer.projected_metal import HEADER as ALPHA_HEADER

    source, original, reduced = inputs()
    factor_probe, tile_probe = factors(mx), tile(mx, ALPHA_HEADER)
    archive = {}
    with np.load(source, allow_pickle=False) as capture:
        location, camera, packed = witnesses(capture)
        n = len(packed)
        operands = [mx.array(capture[key]) for key in (*PROJECTED, "ids", "offsets")]
        spec = mx.array([256, 192, TILE, ROW, location], dtype=mx.uint32)

        def factor(input_rows, camera_values):
            count = len(input_rows)
            (output,) = factor_probe(
                inputs=[mx.array(input_rows), mx.array(camera_values), mx.array([count], dtype=mx.uint32)],
                output_shapes=[(count, FACTOR_SIZE)], output_dtypes=[mx.float32],
                grid=(count, 1, 1), threadgroup=(min(count, 64), 1, 1),
            )
            mx.eval(output)
            check(np.isfinite(np.asarray(output)).all(), "Native directional frame is nonfinite")
            return output

        all_frames = factor(packed, camera)
        archive["frames"] = np.asarray(all_frames)
        check(np.flatnonzero(archive["frames"][:, 0]).tolist() == [ROW] and
              archive["frames"][ROW, 0] == 1.0 and
              not archive["frames"][np.arange(n) != ROW].any(), "Native directional eligibility mask differs")

        def run(cotangent, frame):
            results = tile_probe(inputs=[*operands, cotangent, frame, spec],
                                 output_shapes=[(4,), (256, 7)], output_dtypes=[mx.float32, mx.float32],
                                 grid=(256, 1, 1), threadgroup=(256, 1, 1))
            mx.eval(results)
            return results

        def replace(baseline, factor_frame, total):
            mask = ((mx.arange(n) == ROW) & (factor_frame[0] == 1.0))[:, None]
            observed = mx.where(mask, total[:3], mx.array(baseline))
            mx.eval(observed)
            return np.asarray(observed)

        _, controlled, control_camera, expected, _, _ = control_case()
        control_frames = factor(controlled, control_camera)
        archive["control_frames"] = np.asarray(control_frames)
        check(archive["control_frames"][:, 0].tobytes() == expected.astype(np.float32).tobytes() and
              expected.tolist() == [False, False, True, False], "Native ordinary, near-plane or clamped controls differ")
        signed_baseline = capture["deterministic_signed_world_means"].copy()
        signed_baseline[:3] = [.125, -0.0, -.75]
        for i in (0, 1, 3):
            total, lanes = run(mx.array(capture["signed_cotangent"]), control_frames[i])
            check(np.asarray(total).tobytes() == np.zeros(4, np.float32).tobytes() and not np.asarray(lanes).any() and
                  replace(signed_baseline, control_frames[i], total).tobytes() == signed_baseline.tobytes(),
                  "Bypass changed ordinary or clamped baseline bytes")
        forced = packed[ROW:ROW+1].copy()
        forced[:, 23] = 1
        forced_frame = factor(forced, camera)[0]
        total, lanes = run(mx.array(capture["signed_cotangent"]), forced_frame)
        check(not np.asarray(forced_frame).any() and not np.asarray(lanes).any() and
              replace(signed_baseline, forced_frame, total).tobytes() == signed_baseline.tobytes(),
              "Clamped retained witness changed its baseline bytes")

        outcomes = {}
        frame = all_frames[ROW]
        tile_ids = capture["ids"][capture["offsets"][TILE]:capture["offsets"][TILE+1]]
        index, = np.flatnonzero(tile_ids == ROW)
        projected = [capture[name] for name in PROJECTED]
        for name in ("loss", "signed"):
            cotangent = mx.array(capture[f"{name}_cotangent"])
            total, lanes = run(cotangent, frame)
            first = [np.asarray(total), np.asarray(lanes)]
            check(all(np.isfinite(value).all() for value in first), "Nonfinite directional tile output")
            for _ in range(3):
                observed = run(cotangent, frame)
                check(all(np.asarray(value).tobytes() == original_value.tobytes()
                          for value, original_value in zip(observed, first, strict=True)), "Repeated directional output differs")
            _, oracle_active = tile_derivative(projected, tile_ids, index, capture[f"{name}_cotangent"])
            check(first[0][3] == oracle_active[index].sum() and
                  np.array_equal(first[1][:, 3], oracle_active[index]), "Native active witness pixels differ")
            for route in ("atomic", "deterministic"):
                baseline = capture[f"{route}_{name}_world_means"]
                result = replace(baseline, frame, total)
                keep = np.arange(n) != ROW
                check(result[keep].tobytes() == baseline[keep].tobytes() and
                      result[ROW].tobytes() == first[0][:3].tobytes(), "Nonwitness world-mean bytes changed")
                archive[f"{route}_{name}_means"] = result
            archive[f"{name}_lanes"], archive[f"{name}_directional"] = first[1], first[0]
            frozen = original[name]["routes"]["deterministic"]["world_to_native_input_fp64"]["means"]["reference"]
            pure = original[name]["routes"]["deterministic"]["world_to_pure_fp64"]["means"]["reference"]
            comparison = compared(first[0][:3].astype(float), np.asarray(frozen))
            outcomes[name] = dict(
                exact_repeats=3, exact_nonwitness_rows=n-1, active_pixels=int(first[0][3]),
                fixed_native_input_fp64=dict(**comparison, passed=comparison["max_scaled"] <= 1),
                pure_fp64_diagnostic=compared(first[0][:3].astype(float), np.asarray(pure)),
                reduced_fixed_native_input_ratio={
                    route: reduced[f"{name}_{route}"]["fixed_native_input_product"]["max_scaled"]
                    for route in ("atomic", "deterministic")
                },
            )
    path = directory / "phase367_native_directional_outputs.npz"
    with path.open("xb") as stream:
        np.savez(stream, **archive)
    return dict(native_outputs_sha256=digest(path), cases=outcomes, control_bytes_preserved=True,
                complete_signed_and_loss_gate=all(case["fixed_native_input_fp64"]["passed"] for case in outcomes.values()),
                scoped_rows=1, scoped_tiles=1, dev_reads=0, final_reads=0, raw_image_reads=0, optimizer_updates=0)


def cpu_preflight(args):
    source, _, _ = inputs()
    with np.load(source, allow_pickle=False) as capture:
        location, _, packed = witnesses(capture)
        ids = capture["ids"][capture["offsets"][TILE]:capture["offsets"][TILE+1]]
        index, = np.flatnonzero(ids == ROW)
        _, mask = tile_derivative([capture[name] for name in PROJECTED], ids, index, capture["signed_cotangent"])
        check(int(mask[index].sum()) == 256 and factor_source().count("if (!eligible) return;") == 1,
              "Unexpected CPU membership or factor bypass")
    _, _, _, control_mask, _, _ = control_case()
    write_report(args.out, dict(status="PASS", jobs=jobs(STAGE), row=ROW, slot=location,
                                eligible_rows=np.flatnonzero(expected_mask(packed)).tolist(),
                                factors_per_row=FACTOR_SIZE, control_gate=control_mask.tolist(),
                                expected_active_pixels=256, raw_image_reads=0))
    return 0


def worker(args):
    require_inherited_lease()
    job = json.loads(args.worker)
    check(job in jobs(STAGE), "Unexpected directional probe")
    expected = json.loads((HERE / "phase291_320/wheels.json").read_bytes())
    actual = json.loads((args.out.parent / "wheel_cache_manifest.json").read_bytes())
    check(actual == expected and not actual["missing"], "Unexpected probe dependencies")
    import mlx.core as mx

    mx.set_cache_limit(6 * 2**30)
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
        check(not args.out.exists(), "CPU preflight output already exists")
        return cpu_preflight(args)
    check(args.resume_from is None and args.stop_after is None, "Directional probe requires one fresh worker")
    sources = (*PINS, CONTRACT, "phase291_320/phase367_directional_mean_metal.py", "run_phase363_reduced_mean_vjp.py",
               "phase291_320/phase362_reduced_mean_pullback.py", "phase291_320/phase355_conditioned_inputs.py",
               "phase291_320/audit_phase355_conditioned_vjp.py", "phase291_320/audit_phase362_mean_transport.py",
               "phase291_320/wheels.json", "run_phase334_kitchen_final.py",
               "../../../../mlx_gs/renderer/projected_metal.py", "../../../../mlx_gs/training/gradient_reference.py")
    with patch.object(admission, "CEILING", GPU_CEILING), patch.object(training_lease, "stable_gate", shared_admission):
        return campaign(args, STAGE, Path(__file__).name, jobs, summarize, sources)


if __name__ == "__main__":
    sys.exit(main())
