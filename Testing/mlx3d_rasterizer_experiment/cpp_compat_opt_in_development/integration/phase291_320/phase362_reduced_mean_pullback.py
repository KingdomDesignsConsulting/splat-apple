"""CPU model of a selectively stabilized world-mean VJP at fixed projected inputs."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from audit_phase355_conditioned_vjp import (
    FIELDS, PROJECTED, ROW, TILE, comparison, gradient_reference, push_to_world, tile_derivative,
)

CAPTURE = "462eb2457a1ab4c1624fcaa6aaa21d4cdf90be7a1107b5c3e4c05e5b169ede5f"
RHO_LIMIT = np.float32(2**-15)
NEAR_LIMIT = np.float32(.02)
F = np.float32


def eligibility(covariance, depth, clamped):
    """Conservative near-plane/ill-conditioning gate; discrete and nonsmooth."""
    trace = F(covariance[0, 0] + covariance[1, 1])
    if not (F(.01) < depth <= NEAR_LIMIT and not clamped and np.isfinite(trace) and trace > 0):
        return False, None
    a, b, c, d = (covariance / trace).ravel()
    rho = float(F(a*d-b*c))
    return bool(0 < rho <= RHO_LIMIT), rho


def wedge(a, b):
    """CPU emulate the existing pair of float32 fused multiply-adds."""
    rounded = F(a[1] * b[0])
    leading = F(float(a[0]) * float(b[1]) - float(rounded))
    remainder = F(-float(a[1]) * float(b[0]) + float(rounded))
    return F(leading + remainder)


def local_axes(e, v):
    return np.array([[wedge(e, (-col[1], col[0])), wedge(e, col)] for col in v.T], dtype=F).T


def reduced_pullback(scales, quaternion, pose, intrinsics, projected_mean, depth, d_mean, d_conic):
    """Emulate the reduced-chain candidate, excluding renderer and reduction costs."""
    pose, intrinsics = np.asarray(pose, dtype=F), np.asarray(intrinsics, dtype=F)
    rotation, focal = pose[:3, :3], intrinsics[:2]
    ratio_xy = (projected_mean - intrinsics[2:]) / focal
    view_rows = rotation[:2] - np.outer(ratio_xy, rotation[2])
    jacobian = focal[:, None] * view_rows / depth
    derivatives = np.stack([
        -(focal / (depth * depth))[:, None]
        * (rotation[2, j] * view_rows + view_rows[:, j, None] * rotation[2])
        for j in range(3)
    ])
    q = quaternion / np.sqrt(quaternion @ quaternion + F(1e-12))
    u = q[1:]
    eye = np.eye(3, dtype=F)
    axes3 = ((1 - 2*(u@u))*eye + 2*np.outer(u, u) + 2*q[0]*np.cross(u, eye).T) * np.exp(scales)
    axes = jacobian @ axes3
    d_axes = derivatives @ axes3
    direction = axes[:, int(np.argmax(np.sum(axes*axes, axis=0)))]
    magnitude = np.linalg.norm(direction)
    basis = direction/magnitude if magnitude else np.array([1, 0], dtype=F)
    local = local_axes(basis, axes)
    c00 = F(.3) + local[0] @ local[0]
    c10 = local[0] @ local[1]
    determinant = F(.09) + F(.3)*np.sum(axes*axes)
    for i in range(3):
        for j in range(i):
            area = wedge(axes[:, i], axes[:, j])
            determinant += area * area
    small_pivot = np.sqrt(determinant / c00)
    white = np.array([[1/np.sqrt(c00), 0], [-c10/c00/small_pivot, 1/small_pivot]], dtype=F)
    transform = white @ np.array([basis, [-basis[1], basis[0]]], dtype=F)
    symmetric = (d_conic + d_conic.T) * F(.5)
    transformed = transform @ symmetric @ transform.T
    products = transformed @ (white @ local)
    directions = np.stack([white @ local_axes(basis, derivative) for derivative in d_axes])
    return jacobian.T @ d_mean - F(2)*np.einsum("ij,kij->k", products, directions)


def compare(actual, expected):
    return comparison(np.asarray(actual, dtype=float), np.asarray(expected, dtype=float))


def actual_cases(capture):
    values = [capture[f"parameter_{name}"] for name in FIELDS]
    pose = capture["pose"]
    intrinsics = capture["intrinsics"]
    eligible, rho = eligibility(capture["covariance"][ROW], capture["depth"][ROW], capture["clamped"][ROW])
    if not eligible:
        raise ValueError("Retained witness no longer meets the frozen eligibility gate")
    members = capture["ids"][capture["offsets"][TILE]:capture["offsets"][TILE+1]]
    position, = np.flatnonzero(members == ROW)
    native_projection = [capture[name] for name in PROJECTED]
    pure_projection = gradient_reference.project([value.astype(np.float64) for value in values],
                                                 pose.astype(np.float64), intrinsics.astype(np.float64))
    cohorts = {}
    for kind in ("loss", "signed"):
        cotangent = capture[f"{kind}_cotangent"]
        oracle_projected, active = tile_derivative(native_projection, members, position, cotangent)
        pure_projected, pure_active = tile_derivative(pure_projection, members, position, cotangent)
        oracle, oracle_convergence = push_to_world(values, pose.astype(float), intrinsics, oracle_projected)
        pure, pure_convergence = push_to_world(values, pose.astype(float), intrinsics, pure_projected)
        routes = {}
        for route in ("atomic", "deterministic"):
            native_gradient = capture[f"{route}_{kind}_world_means"][ROW]
            projected = [capture[f"{route}_{kind}_projected_{field}"][ROW] for field in PROJECTED]
            stage, stage_convergence = push_to_world(values, pose.astype(float), intrinsics, projected)
            estimate = reduced_pullback(values[1][ROW], values[2][ROW], pose, intrinsics,
                                        native_projection[0][ROW], capture["depth"][ROW], *projected[:2])
            stage_accuracy = compare(estimate, stage[0])
            original = compare(native_gradient, stage[0])
            if not (stage_accuracy["passed"] and stage_accuracy["max_scaled"] < original["max_scaled"]
                    and stage_convergence["means"]["passed"] and oracle_convergence["means"]["passed"]
                    and pure_convergence["means"]["passed"] and not np.any(active != pure_active)):
                raise ValueError("Stage-local improvement or independent derivative convergence failed")
            routes[route] = dict(stage_local=stage_accuracy, original_stage_local=original,
                                 native_input_product=compare(estimate, oracle[0]),
                                 pure_fp64_product=compare(estimate, pure[0]))
        cohorts[kind] = routes
    return dict(eligible=eligible, normalized_determinant=rho, cases=cohorts)


def controls():
    """A nominal control and a rotated, independently created near-plane control."""
    intrinsics = np.array([170, 210, 127.5, 95.5], dtype=F)
    pose = np.eye(4, dtype=F)
    d_mean = np.array([.001, -.002], dtype=F)
    d_conic = np.array([[.9, -.4], [-.4, .2]], dtype=F)
    results = {}
    for label, position, scale, rotation, expected in (
        ("nominal", [0.03, -.08, 1.2], [.1, .15, .08], [1, 0, 0, 0], False),
        ("near_well_conditioned", [0.012, -.008, .015], [.1, .15, .08], [1, 0, 0, 0], False),
        ("rotated_conditioned", [.18, -.14, .015], [.23, .0002, .002], [.95, .11, -.22, .14], True),
    ):
        values = [np.asarray([value], dtype=F) for value in (
            position, np.log(scale), rotation, [-1], [[.1, -.2, .3]])]
        projected = gradient_reference.project([value.astype(np.float64) for value in values],
                                               pose.astype(np.float64), intrinsics.astype(np.float64))
        covariance = np.linalg.inv(projected[1][0]).astype(F)
        depth = F(position[2])
        eligible, rho = eligibility(covariance, depth, False)
        if eligible != expected or eligibility(covariance, depth, True)[0]:
            raise ValueError("Eligibility did not select the intended control")

        def objective(p):
            mean, conic, _, _ = gradient_reference.project(p, pose.astype(np.float64), intrinsics.astype(np.float64))
            return float(mean[0] @ d_mean + np.sum(conic[0] * d_conic))

        coarse = gradient_reference.difference(objective, values, step=1e-6)[0][0]
        fine = gradient_reference.difference(objective, values, step=5e-7)[0][0]
        agreement = gradient_reference.compare(coarse, fine, 2e-7, 2e-4)
        if not agreement["passed"]:
            raise ValueError("Control differences failed convergence")
        estimate = reduced_pullback(values[1][0], values[2][0], pose, intrinsics,
                                    projected[0][0].astype(F), depth, d_mean, d_conic)
        accuracy = compare(estimate, fine)
        if not accuracy["passed"]:
            raise ValueError("Conditioned control differs from independent finite difference")
        # An arbitrary nonzero baseline demonstrates exact selector behavior.
        baseline = np.array([0.125, -0.0, -0.75], dtype=F)
        selected = estimate if eligible else baseline
        results[label] = dict(eligible=eligible, normalized_determinant=rho, stage_local=accuracy,
                              finite_difference_convergence=agreement, passes_through=selected.tobytes() == baseline.tobytes())
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if sha256(args.capture.read_bytes()).hexdigest() != CAPTURE:
        raise ValueError("Expected the exact retained Phase 355 native capture")
    with np.load(args.capture, allow_pickle=False) as capture:
        evidence = actual_cases(capture)
    outcomes = dict(phase=362, status="VERIFIED", capture_sha256=CAPTURE, witness=evidence,
                    controls=controls(), native_invocations=0, uses_frozen_native_forward_inputs=True,
                    applicability="CPU emulator; no runtime backend or Metal behavior tested")
    with args.out.open("x") as stream:
        json.dump(outcomes, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
