"""Compare conditioned mean pullbacks using the exact Phase 355 projected gradients."""
import argparse
import json
from pathlib import Path

import numpy as np

from phase355_conditioned_inputs import FIELDS, ROW, ID, TILE
from audit_phase355_conditioned_vjp import PROJECTED, authenticate, push_to_world, tile_derivative
from qualification_common import digest, write_report
from run_phase297_replay import check


CAPTURE_SHA = "462eb2457a1ab4c1624fcaa6aaa21d4cdf90be7a1107b5c3e4c05e5b169ede5f"
ATOL, RTOL = 8e-6, 3e-4


def adjugate(matrix):
    return np.array([[matrix[1, 1], -matrix[0, 1]], [-matrix[1, 0], matrix[0, 0]]])


def screen_factors(params, pose, intrinsic, camera_center):
    _, scales, quat, _, _ = params
    x, y, z = camera_center
    fx, fy = intrinsic[:2]
    rotation = pose[:3, :3]
    jacobian = np.array([[fx/z, 0, -fx*x/z**2], [0, fy/z, -fy*y/z**2]])
    derivatives = np.empty((3, 2, 3), dtype=float)
    derivatives[0] = [[0, 0, -fx/z**2], [0, 0, 0]]
    derivatives[1] = [[0, 0, 0], [0, 0, -fy/z**2]]
    derivatives[2] = [[-fx/z**2, 0, 2*fx*x/z**3], [0, -fy/z**2, 2*fy*y/z**3]]
    derivatives = np.einsum("kij,ka,jb->aib", derivatives, rotation, rotation)
    scalar, *vector = quat/np.sqrt(quat @ quat + 1e-12)
    q = np.asarray(vector)
    cross_matrix = np.cross(q, np.eye(3)).T
    gaussian_axes = ((1-2*(q@q))*np.eye(3) + 2*np.outer(q, q) + 2*scalar*cross_matrix)*np.exp(scales)
    center_jacobian = jacobian @ rotation
    projected_axes = center_jacobian @ gaussian_axes
    d_axes = derivatives @ gaussian_axes
    cov = projected_axes @ projected_axes.T + np.eye(2)*.3
    d_cov = d_axes @ projected_axes.T + projected_axes @ d_axes.transpose(0, 2, 1)
    return center_jacobian, cov, d_cov


def mean_pullbacks(matrix, det, conic, d_cov, g_conic):
    """Differentiate lifted quotient models and the captured inverse shortcut."""
    adj = adjugate(matrix)
    columns = {"quotient_adjugate": [], "quotient_captured_conic": [], "captured_inverse_shortcut": []}
    for d in d_cov:
        d_adjugate = adjugate(d)
        d_det = (d[0, 0]*matrix[1, 1] + matrix[0, 0]*d[1, 1]
                 - d[0, 1]*matrix[1, 0] - matrix[0, 1]*d[1, 0])
        columns["quotient_adjugate"].append(np.sum(g_conic * (d_adjugate/det - (adj/det)*(d_det/det))))
        columns["quotient_captured_conic"].append(np.sum(g_conic * (d_adjugate/det - conic*(d_det/det))))
        columns["captured_inverse_shortcut"].append(np.sum(g_conic * (-conic @ d @ conic)))
    return {key: np.array(value) for key, value in columns.items()}


def compared(value, reference):
    error = np.abs(value - reference)
    return dict(values=value.tolist(), max_abs=float(error.max()),
                max_scaled=float(np.max(error/(ATOL + RTOL*np.abs(reference)))))


def sum_in_order(pixels, *, balanced):
    values = pixels.astype(np.float32)
    if balanced:
        while values.shape[0] > 1:
            values = values[::2] + values[1::2]
        return values[0]
    total = np.zeros(values.shape[1:], dtype=np.float32)
    for row in values:
        total += row
    return total


def fixed_order_controls(capture, kind, j64, cov, d_cov):
    """Quantize and sum independent pixel contributions without changing any branch."""
    left, right = map(int, capture["offsets"][TILE:TILE+2])
    ids = capture["ids"][left:right]
    witness, = np.flatnonzero(ids == ROW)
    projected = [capture[name] for name in PROJECTED]
    signed = capture[f"{kind}_cotangent"]
    top, left = TILE // 16 * 16, TILE % 16 * 16
    singleton = np.zeros_like(signed)
    center, conic = [], []
    for y, x in np.ndindex(16, 16):
        y, x = y+top, x+left
        singleton[y, x] = signed[y, x]
        gradient, _ = tile_derivative(projected, ids, witness, singleton)
        singleton[y, x] = 0
        center.append(gradient[0])
        conic.append(gradient[1])
    terms = {name: np.stack(values) for name, values in (("center", center), ("conic", conic))}
    reference, _ = tile_derivative(projected, ids, witness, signed)
    for field, value in zip(("center", "conic"), reference[:2], strict=True):
        check(np.allclose(terms[field].sum(axis=0), value, atol=1e-9, rtol=1e-11),
              "Per-pixel contributions do not sum to the independent tile derivative")
    det, inverse = np.linalg.det(cov), np.linalg.inv(cov)

    def transport(center, conic):
        return j64.T @ center + mean_pullbacks(cov, det, inverse, d_cov, conic)["quotient_adjugate"]

    expected = transport(*reference[:2])
    return {
        "reference_fp64": expected.tolist(),
        "serial_fp32": compared(transport(*(sum_in_order(value, balanced=False) for value in terms.values())), expected),
        "pairwise_fp32": compared(transport(*(sum_in_order(value, balanced=True) for value in terms.values())), expected),
    }


def analyze(capture):
    check(int(capture["stable_ids"][ROW]) == ID and not bool(capture["clamped"][ROW]), "Wrong diagnostic row")
    values = [capture["parameter_"+name] for name in FIELDS]
    params = [value[ROW].astype(float) for value in values]
    pose = capture["pose"].astype(float)
    intrinsic = capture["intrinsics"]
    cam64 = (pose @ np.append(params[0], 1))[:3]
    depth = float(capture["depth"][ROW])
    projected = capture["means"][ROW]
    observed_center = np.append((projected.astype(float) - intrinsic[2:]) * depth / intrinsic[:2], depth)
    j64, pure_cov, pure_derivative = screen_factors(params, pose, intrinsic, cam64)
    j_observed, _, observed_derivative = screen_factors(params, pose, intrinsic, observed_center)
    pure_det = np.linalg.det(pure_cov)
    pure_conic = np.linalg.inv(pure_cov)
    native_cov = capture["covariance"][ROW].astype(float)
    native_det = float(capture["determinant"][ROW])
    native_conic = capture["conics"][ROW].astype(float)
    cases = {}
    for kind in ("loss", "signed"):
        routes = {}
        for route in ("atomic", "deterministic"):
            g_proj = [capture[f"{route}_{kind}_projected_{name}"][ROW].astype(float) for name in PROJECTED]
            g_center, g_conic = g_proj[:2]
            fd = push_to_world(values, pose, intrinsic, g_proj)[0][0]
            pure_cov_terms = mean_pullbacks(pure_cov, pure_det, pure_conic, pure_derivative, g_conic)
            center64 = j64.T @ g_center
            result64 = center64 + pure_cov_terms["quotient_adjugate"]
            check(np.allclose(result64, fd, atol=2e-7, rtol=2e-4), "Analytic pure pullback differs from independent finite differences")
            center_observed = j_observed.T @ g_center
            observed_cov_terms = mean_pullbacks(native_cov, native_det, native_conic, observed_derivative, g_conic)
            native = capture[f"{route}_{kind}_world_means"][ROW].astype(float)
            routes[route] = dict(
                center_contribution_fp64=center64.tolist(),
                conic_contribution_fp64=pure_cov_terms["quotient_adjugate"].tolist(),
                pure_fp64=result64.tolist(),
                pure_vs_independent_fd=compared(result64, fd),
                native_vs_pure_fp64=compared(native, result64),
                native_anchored_variants={
                    name: compared(center_observed + gradient, result64) for name, gradient in observed_cov_terms.items()
                },
            )
        cases[kind] = routes
    fixed_order = {kind: fixed_order_controls(capture, kind, j64, pure_cov, pure_derivative) for kind in cases}
    return dict(capture_sha256=CAPTURE_SHA, stable_id=ID, row=ROW, native_rounded_determinant=native_det,
                determinant_of_lifted_native_covariance=float(np.linalg.det(native_cov)),
                full_fp64_determinant=float(pure_det), camera_full_fp64=cam64.tolist(),
                camera_native_anchor=observed_center.tolist(), cases=cases, fixed_order_sum_controls=fixed_order)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--phase355-report", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    check(not args.out.exists(), "Transport readback already exists")
    _, _, path = authenticate(args.phase355_report)
    check(digest(path) == CAPTURE_SHA, "Unexpected archived Phase 355 capture")
    with np.load(path, allow_pickle=False) as capture:
        result = analyze(capture)
    write_report(args.out, dict(status="VERIFIED", phase=362, scope="CPU-only input pullback diagnosis", **result))
