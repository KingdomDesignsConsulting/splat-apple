"""Experimental first-order appearance through the unchanged bounded compositor."""
from math import sqrt

import mlx.core as mx

from mlx_gs.training.bounded_tiles import render


def effective_dc(means, coefficients, world_to_camera):
    """Fold SH1 into the DC coefficient for this fixed rigid camera.

    The view vector runs from camera center to Gaussian. Coefficients use
    DC, -Y, Z, -X and the frozen SH0 renderer still owns the RGB clamp.
    """
    if (means.ndim != 2 or means.shape[1] != 3 or coefficients.shape != (means.shape[0], 4, 3)
            or world_to_camera.shape != (4, 4)
            or any(value.dtype != mx.float32 for value in (means, coefficients, world_to_camera))):
        raise ValueError("Expected float32 means, four SH coefficients and a rigid 4x4 camera")
    rotation = world_to_camera[:3, :3]
    center = -(rotation.T @ world_to_camera[:3, 3])
    displacement = means - center
    norm_squared = mx.sum(mx.square(displacement), axis=1, keepdims=True)
    unit = displacement * mx.rsqrt(mx.maximum(norm_squared, 1e-16))
    basis = mx.stack((-unit[:, 1], unit[:, 2], -unit[:, 0]), axis=1)
    return coefficients[:, :1, :] + sqrt(3) * mx.sum(basis[:, :, None] * coefficients[:, 1:, :], axis=1, keepdims=True)


def render_sh1(params, camera):
    """Use an SH1-sized parameter array while retaining the frozen SH0 geometry."""
    return render({**params, "sh_coeffs": effective_dc(params["means"], params["sh_coeffs"], camera.W2C)}, camera)
