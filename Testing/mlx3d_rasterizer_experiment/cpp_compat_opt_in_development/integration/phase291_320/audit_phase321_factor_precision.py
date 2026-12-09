"""CPU float32 factor emulation at authenticated Phase 299 pixel weights."""
import argparse
import json
from pathlib import Path

import numpy as np

from audit_phase298_independent import decimal_gradient
from audit_phase299_native_reference import ck, digest


def fma(a, b, c):
    return np.float32(np.float64(a) * np.float64(b) + np.float64(c))


def wedge(a, b):
    product = a[..., 1] * b[..., 0]
    return fma(a[..., 0], b[..., 1], -product) + fma(-a[..., 1], b[..., 0], product)


def coordinates(basis, values):
    rotated = np.stack((-values[..., 1], values[..., 0]), axis=-1)
    return np.stack((wedge(basis, rotated), wedge(basis, values)), axis=-1)


def factor_gradient(mean, scale, quaternion, pose, focal, xy, weights):
    """Project, whiten and differentiate with float32, before pixel reduction."""
    xyz = pose[:3] @ np.r_[mean, np.float32(1)]
    inverse_z = np.float32(1) / xyz[2]
    leading_terms = (focal * inverse_z)[:, None] * pose[:2, :3]
    perspective_terms = -(focal * xyz[:2]) * (inverse_z * inverse_z)
    jacobian = leading_terms + perspective_terms[:, None] * pose[2, :3]
    inverse_length = np.float32(1) / np.sqrt(np.dot(quaternion, quaternion) + np.float32(1e-12))
    q = quaternion * inverse_length
    lengths = np.exp(scale)
    units = np.eye(3, dtype=np.float32)
    cross_q = np.cross(q[1:], units)
    rotation = units + 2 * (q[0] * cross_q + np.cross(q[1:], cross_q))
    axes = (rotation @ jacobian.T) * lengths[:, None]
    derivative = np.empty((4, 3, 2), dtype=np.float32)
    for component in range(4):
        tangent = -q * q[component]
        tangent[component] += 1
        tangent *= inverse_length
        dcross = np.cross(tangent[1:], units)
        dr = 2 * (tangent[0] * cross_q + q[0] * dcross +
                  np.cross(tangent[1:], cross_q) + np.cross(q[1:], dcross))
        derivative[component] = (dr @ jacobian.T) * lengths[:, None]

    longest = axes[np.argmax(np.sum(axes * axes, axis=1))]
    norm = np.linalg.norm(longest)
    basis = longest / norm if norm else np.array([1, 0], dtype=np.float32)
    local = coordinates(basis, axes)
    c00, c10, determinant = np.float32(.3), np.float32(0), np.float32(.09)
    for column, axis in enumerate(local):
        c00 += axis[0] * axis[0]
        c10 += axis[0] * axis[1]
        determinant += np.float32(.3) * np.dot(axis, axis)
        for previous in range(column):
            area = wedge(axes[column], axes[previous])
            determinant += area * area
    inv0 = np.float32(1) / np.sqrt(c00)
    inv1 = np.float32(1) / np.sqrt(determinant / c00)
    ratio = c10 / c00

    def whiten(values):
        return np.stack((values[..., 0] * inv0,
                         fma(-ratio, values[..., 0], values[..., 1]) * inv1), axis=-1)

    whitened_pixels = whiten(coordinates(basis, xy))
    axes_dot = whitened_pixels @ whiten(local).T
    dq = whiten(coordinates(basis, derivative))
    scale_partials = (weights[:, None] * axes_dot) * axes_dot
    quat_partials = weights[:, None] * np.einsum("pa,kpa->pk", axes_dot, whitened_pixels @ dq.transpose(0, 2, 1))
    contributions = np.c_[scale_partials, quat_partials]
    return np.sum(contributions, axis=0, dtype=np.float32), contributions


def audit(worker, capture_worker, checkpoint):
    original = json.loads(capture_worker.read_text())["result"]
    current = json.loads(worker.read_text())["result"]
    capture = capture_worker.with_suffix(".private.npz")
    native = worker.with_suffix(".private.npz")
    if not (digest(checkpoint) == original["checkpoint_sha"] == current["checkpoint_sha256"]
            and digest(capture) == original["reference_dump_sha"] == current["capture_sha256"]
            and digest(native) == current["native_pixel_sha256"]):
        raise ValueError("Checkpoint or capture identity differs")
    identity = {
        "287": "32a5ca772f367322dfd723fb8e1790fe1ad8149904cfd926d3f73f3f374b3da2",
        "296": "65a01539393b4bb222c064e0120f98d810d7b6fe4151b6614461a98aadac8182",
    }[current["case"]]
    _, arrays = ck.load(checkpoint, identity)
    row = current["row"]
    if not (row == original["row"] and int(arrays["ids"][row]) == current["gaussian"] == original["id"]):
        raise ValueError("Checkpoint lineage differs")
    mean, scale, quaternion = [arrays["parameter_" + field][row] for field in ("means", "scales", "quaternions")]
    with np.load(capture, allow_pickle=False) as data, np.load(native, allow_pickle=False) as side:
        pose, focal = data["W2C"], data["intrinsics"][:2].astype(np.float32)
        width = data["rgb"].shape[1]
        p = side["pixels"]
        xy = np.stack((p % width, p // width), axis=1).astype(np.float32) - data["means"][row]
        cases = {}
        for name, details in current["cases"].items():
            weights = side[name + "_weights"]
            observed, pieces = factor_gradient(mean, scale, quaternion, pose, focal, xy, weights)
            reference = decimal_gradient(mean, scale, quaternion, pose, focal, xy, weights)
            error = abs(observed - reference)
            gate = np.array(details["allowed_errors"])
            cases[name] = dict(cpu_emulated=observed.tolist(), decimal_reference=reference.tolist(),
                               contribution_abs_sum=np.abs(pieces).sum(axis=0).tolist(),
                               max_abs_error=float(error.max()), max_fraction_of_gate=float((error / gate).max()),
                               matches_phase299_gate=bool((error <= gate).all()))
    return dict(case=current["case"], checkpoint_sha256=digest(checkpoint),
                capture_sha256=digest(capture), pixel_weights_sha256=digest(native), cases=cases)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", action="append", nargs=3, type=Path, required=True)
    values = [audit(*fields) for fields in parser.parse_args().case]
    print(json.dumps(dict(scope="CPU model of geometry and contraction at original native pixel weights",
                          metal_execution=False, tested=values), indent=2, allow_nan=False))
