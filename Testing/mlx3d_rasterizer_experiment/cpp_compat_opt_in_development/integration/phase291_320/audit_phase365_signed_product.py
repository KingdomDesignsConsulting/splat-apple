"""Isolate signed mean error from pixel arithmetic and accumulation on one native tile."""
import argparse
import json
from pathlib import Path

import numpy as np

from phase355_conditioned_inputs import FIELDS, ROW, ID, TILE
from audit_phase355_conditioned_vjp import PROJECTED, authenticate, tile_derivative
from audit_phase362_mean_transport import CAPTURE_SHA, compared, screen_factors, sum_in_order
from qualification_common import HERE, digest, write_report
from run_phase297_replay import check


def kernel_style_terms(projected, ids, witness, signed, dtype, *, fixed=None):
    """Tile-local arithmetic model. The active set may come from the independent oracle."""
    means, conics, opacities, colors = [np.asarray(field[ids], dtype=dtype) for field in projected]
    top, left = (TILE // 16)*16, (TILE % 16)*16
    yy, xx = np.mgrid[top:top+16, left:left+16]
    pixels = np.stack((xx.ravel(), yy.ravel()), axis=1).astype(dtype)
    signed = signed[top:top+16, left:left+16].reshape(-1, 3).astype(dtype)
    delta = pixels[None, :, :] - means[:, None, :]
    dx, dy = delta.transpose(2, 0, 1)
    q00, q01, q10, q11 = conics.reshape(-1, 4).T[:, :, None]
    power = dtype(-.5)*(q00*dx*dx + (q01+q10)*dx*dy + q11*dy*dy)
    exp_power = np.exp(np.minimum(power, dtype(0)))
    exponent = -exp_power*opacities
    if dtype is np.float32:
        alpha = dtype(1)-np.exp(exponent)
    else:
        alpha = -np.expm1(exponent)
    alpha = np.where(power <= 0, alpha, dtype(0))
    thresholded = np.where(alpha >= dtype(1/255), alpha, dtype(0))
    effective_prefixes = np.cumprod(dtype(1)-thresholded, axis=0, dtype=dtype)
    modeled_active = (thresholded > 0) & (effective_prefixes >= dtype(1e-4))
    active = modeled_active if fixed is None else fixed
    effective_alpha = np.where(active, alpha, dtype(0))
    transmittance = np.ones(len(pixels), dtype=dtype)
    for row in effective_alpha:
        transmittance *= dtype(1)-row
    suffix = np.zeros((len(pixels), 3), dtype=dtype)
    for k in range(len(ids)-1, witness, -1):
        survive = dtype(1)-effective_alpha[k]
        transmittance /= survive
        suffix = effective_alpha[k, :, None]*colors[k]+survive[:, None]*suffix
    survive = dtype(1)-effective_alpha[witness]
    transmittance /= survive
    weighted_color = signed*(colors[witness] - suffix)
    color_dot = weighted_color[:, 0]+weighted_color[:, 1]+weighted_color[:, 2]
    d_power = (transmittance*color_dot)*survive*exp_power[witness]*opacities[witness, 0]
    d_power = np.where(active[witness], d_power, dtype(0))
    cross = dtype(.5)*(q01[witness, 0]+q10[witness, 0])
    x, y = dx[witness], dy[witness]
    g_center = d_power[:, None]*np.stack((q00[witness, 0]*x+cross*y, cross*x+q11[witness, 0]*y), axis=1)
    g_conic = dtype(-.5)*d_power[:, None]*np.stack((x*x, x*y, x*y, y*y), axis=1)
    return (g_center, g_conic.reshape(-1, 2, 2)), modeled_active, power[witness], alpha[witness]


def reduce_terms(values, name):
    if name == "float64":
        return values.sum(axis=0, dtype=np.float64)
    if name == "serial_float32":
        return sum_in_order(values, balanced=False)
    if name == "pairwise_float32":
        return sum_in_order(values, balanced=True)
    if name == "eight_group_assumed_pairwise_float32":
        groups = np.split(values, 8, axis=0)
        parts = np.stack([sum_in_order(group, balanced=True) for group in groups])
        return sum_in_order(parts, balanced=False)
    if name == "compensated_float32":
        total, compensation = (np.zeros(values.shape[1:], dtype=np.float32) for _ in range(2))
        for row in values.astype(np.float32):
            adjusted = row - compensation
            next_value = total + adjusted
            compensation = (next_value-total) - adjusted
            total = next_value
        return total
    raise ValueError(f"Unknown accumulation policy {name}")


POLICIES = ("float64", "serial_float32", "compensated_float32",
            "pairwise_float32", "eight_group_assumed_pairwise_float32")


def trial(capture, inputs, kind, jacobian, inverse_derivative, target):
    active_ids, row, projected = inputs
    cotangent = capture[f"{kind}_cotangent"]
    frozen, exact_flags = tile_derivative(projected, active_ids, row, cotangent)
    double, double_flags, double_power, double_alpha = kernel_style_terms(
        projected, active_ids, row, cotangent, np.float64, fixed=exact_flags,
    )
    single, single_flags, single_power, single_alpha = kernel_style_terms(
        projected, active_ids, row, cotangent, np.float32, fixed=exact_flags,
    )
    for field, reference in zip(double, frozen[:2], strict=True):
        check(np.allclose(field.sum(axis=0), reference, atol=1e-10, rtol=1e-11),
              "Independent per-pixel arithmetic differs from the authenticated tile reference")
    check(np.array_equal(exact_flags, double_flags), "Float64 alpha branch models differ")

    def transport(center, conic):
        return np.asarray(center, dtype=float) @ jacobian + np.einsum("ab,cab->c", conic.astype(float), inverse_derivative)

    check(np.allclose(transport(*frozen[:2]), target, atol=2e-7, rtol=2e-4),
          "Analytic tangent disagrees with frozen finite-difference reference")
    actual_proj = {
        route: tuple(capture[f"{route}_{kind}_projected_{name}"][ROW].astype(float) for name in PROJECTED[:2])
        for route in ("atomic", "deterministic")
    }
    projected_comparison = {}
    for mode, fields in (("independent_fp64_terms", double), ("kernel_style_fp32_terms", single)):
        routes = {}
        for policy in POLICIES:
            reduced = tuple(reduce_terms(field, policy) for field in fields)
            routes[policy] = dict(
                mean_transport=compared(transport(*reduced), target),
                max_projected_abs_to_native={
                    route: {name: float(np.max(np.abs(value-expected)))
                            for name, value, expected in zip(PROJECTED[:2], reduced, real, strict=True)}
                    for route, real in actual_proj.items()
                },
            )
        projected_comparison[mode] = routes

    directional_comparison = {}
    for name, terms, dtype in (("fp64_math_inputs_fp64_contraction", double, np.float64),
                                ("fp64_math_inputs_fp32_contraction", double, np.float32),
                                ("fp32_kernel_style_inputs_fp64_contraction", single, np.float64),
                                ("fp32_kernel_style_inputs_fp32_contraction", single, np.float32)):
        centers, conics = (values.astype(dtype) for values in terms)
        local_world = centers @ jacobian.astype(dtype) + np.einsum("pab,cab->pc", conics, inverse_derivative.astype(dtype))
        directional_comparison[name] = {
            policy: compared(reduce_terms(local_world, policy), target) for policy in POLICIES
        }

    return dict(target_fixed_native_forward_fp64=target.tolist(),
                native_projected_to_smooth_fp64={route: compared(transport(*real), target) for route, real in actual_proj.items()},
                predicted_float32_branch_changes=int(np.count_nonzero(single_flags != exact_flags)),
                witness_predicted_float32_branch_changes=int(np.count_nonzero(single_flags[row] != exact_flags[row])),
                max_witness_power_error=float(np.max(np.abs(single_power.astype(float)-double_power))),
                max_witness_alpha_error=float(np.max(np.abs(single_alpha.astype(float)-double_alpha))),
                projected_accumulation=projected_comparison, preaggregation_directional=directional_comparison)


def analyze(capture):
    check(int(capture["stable_ids"][ROW]) == ID and not bool(capture["clamped"][ROW]), "Wrong native witness")
    offsets, ids = capture["offsets"], capture["ids"]
    check(np.searchsorted(offsets[1:], np.flatnonzero(ids == ROW), side="right").tolist() == [TILE],
          "Conditioned Gaussian no longer has exactly one tile interaction")
    ids = ids[offsets[TILE]:offsets[TILE+1]]
    witness, = np.flatnonzero(ids == ROW)
    projected = [capture[field] for field in PROJECTED]
    pose, intrinsics = capture["pose"].astype(float), capture["intrinsics"]
    params = [capture["parameter_"+field][ROW].astype(float) for field in FIELDS]
    camera_center = (pose @ np.append(params[0], 1.))[:3]
    jacobian, cov, d_cov = screen_factors(params, pose, intrinsics, camera_center)
    inv = np.linalg.inv(cov)
    slopes = -inv @ d_cov @ inv
    reference_path = HERE / "phase291_320/phase355_conditioned_vjp_readback.json"
    reference_sha = "da3c24900b5aa7eb1dc31e93ceabae5f457161d74f1e56d416dc7b714b11d76f"
    check(digest(reference_path) == reference_sha, "Fixed Phase 355 signed reference differs")
    reference = json.loads(reference_path.read_bytes())["cases"]
    cases = {}
    for kind in ("loss", "signed"):
        target = reference[kind]["routes"]["deterministic"]["world_to_native_input_fp64"]["means"]["reference"]
        cases[kind] = trial(capture, (ids, witness, projected), kind, jacobian, slopes, np.asarray(target))
    return dict(capture_sha256=CAPTURE_SHA, phase355_reference_sha256=reference_sha,
                witness_id=ID, tile=TILE, tile_gaussian_interactions=int(ids.size),
                accumulation_groups=[32]*8, witness_tile_interactions=1,
                tolerance={"absolute": 8e-6, "relative": 3e-4}, cases=cases)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--phase355-report", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    check(not args.out.exists(), "Signed product readback already exists")
    _, _, capture = authenticate(args.phase355_report)
    check(digest(capture) == CAPTURE_SHA, "Unexpected archived native capture")
    with np.load(capture, allow_pickle=False) as native:
        result = analyze(native)
    write_report(args.out, dict(status="VERIFIED", phase=365, scope="CPU arithmetic isolation; no new native execution", **result))
