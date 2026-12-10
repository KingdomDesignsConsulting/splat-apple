"""Read conditioned native lanes and independently separate projected and pullback error."""
import argparse
import json
from pathlib import Path

import numpy as np

from phase355_conditioned_inputs import FIELDS
from audit_phase362_mean_transport import screen_factors, compared
from qualification_common import digest, write_report
from run_phase297_replay import check
from run_phase368_real_scene_mean_vjp import binding


RAW_SHA = "56bf2861fde5862a2bc2ec8d7eb1166ad5d4f278e06b7dd9c539ffc9959f783c"


def analyze(path):
    check(digest(path) == RAW_SHA, "Unexpected archived real-witness supervisor receipt")
    result = json.loads(path.read_bytes())
    artifacts = path.with_name(path.stem + "_artifacts")
    out = {}
    for case in result["matrix"]["cases"]:
        scene, row = case["scene"], case["row"]
        _, _, _, _, _, arrays, _ = binding(scene)
        native = artifacts / f"phase368_{scene}_native.npz"
        check(digest(native) == case["native_outputs_sha256"], "Unexpected real-witness native array archive")
        with np.load(native, allow_pickle=False) as observed:
            pose = observed["pose"].astype(float)
            params = [arrays["parameter_"+name][row].astype(float) for name in FIELDS]
            camera_center = (pose @ np.append(params[0], 1))[:3]
            jacobian, covariance, differential = screen_factors(params, pose, observed["intrinsics"], camera_center)
            inv = np.linalg.inv(covariance)
            d_conics = -inv @ differential @ inv
            cases = {}
            for name, compare in case["cases"].items():
                center = observed[f"{name}_projected_means"][row].astype(float)
                conic = observed[f"{name}_projected_conics"][row].astype(float)
                analytical = jacobian.T @ center + np.einsum("ij,kij->k", conic, d_conics)
                archived = np.asarray(compare["stage_local"]["reference"])
                reference = np.asarray(compare["fixed_native_forward_product"]["reference"])
                check(np.allclose(analytical, archived, atol=2e-7, rtol=2e-4), "Independent stage differential differs")
                reduced = observed[f"{name}_candidate"][row, :3].astype(float)
                directional = observed[f"{name}_directional"][:3].astype(float)
                lanes = observed[f"{name}_directional_lanes"]
                active = lanes[:, :, 3].astype(bool)
                alpha = lanes[:, :, 4][active]
                check(active.sum() == compare["directional"]["native_active_pixels"] and
                      np.isfinite(alpha).all() and np.all(alpha >= np.float32(1/255)), "Actual retained activity differs")
                lane_sum = lanes[:, :, :3].sum(axis=(0, 1), dtype=np.float64)
                cases[name] = dict(
                    retained_stage_fp64_vs_frozen_fd=compared(analytical, archived),
                    retained_projected_to_fp64_product=compared(analytical, reference),
                    projected_cotangent_contribution=(analytical-reference).tolist(),
                    reduced_pullback_contribution=(reduced-analytical).tolist(),
                    directional_product_error=(directional-reference).tolist(),
                    directional_lane_sum_max_abs=float(np.max(np.abs(lane_sum-directional))),
                    minimum_active_alpha=float(alpha.min()), maximum_active_alpha=float(alpha.max()),
                )
            out[scene] = dict(row=row, stable_id=case["stable_id"], covariance_condition_fp64=float(np.linalg.cond(covariance)),
                              covariance_condition_native=float(np.linalg.cond(observed["covariance"][row].astype(float))),
                              native_tiles=case["witness_tiles"], cases=cases)
    return dict(status="VERIFIED", phase=368, supervisor_sha256=RAW_SHA, sources=out,
                signed_model_tolerance_preserved=True, new_numerical_dispatches=0)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--report", required=True, type=Path)
    cli.add_argument("--out", required=True, type=Path)
    args = cli.parse_args()
    check(not args.out.exists(), "Mechanism output already exists")
    write_report(args.out, analyze(args.report))
