"""Isolated Phase 381 projection-fork experiment. No runtime dispatch imports this module."""

import mlx.core as mx

from mlx_gs.renderer.projected_metal import kernels as forward_kernels
from mlx_gs.renderer.rasterizer import TILE_SIZE
from mlx_gs.training.bounded_tiles import MAX_POINTS
from mlx_gs.training.bounded_tiles_keyfix import tile_plan
from mlx_gs.training.deterministic_shape import _backward
from mlx_gs.training.differentiable import FIELDS, inverse, project


def render(params, camera, *, directional=False):
    """Exercise a separate world-gradient fork without modifying the baseline."""
    height, width = camera.H, camera.W
    n = params["means"].shape[0]
    shapes = ((n, 3), (n, 3), (n, 4), (n, 1), (n, 1, 3))
    if not (type(height) is int and type(width) is int and
            0 < height <= 1024 and 0 < width <= 1024 and 0 <= n <= MAX_POINTS):
        raise ValueError("Deterministic VJP exceeds the experimental dimensions or population")
    if set(params) != set(FIELDS) or any(
            params[name].shape != shape or params[name].dtype != mx.float32
            for name, shape in zip(FIELDS, shapes)):
        raise ValueError("Deterministic VJP requires five float32 SH-DC training fields")
    if camera.W2C.shape != (4, 4) or camera.W2C.dtype != mx.float32 or TILE_SIZE != 16:
        raise ValueError("Deterministic VJP requires a float32 4x4 pose and 16x16 tiles")

    def empty_render():
        return mx.zeros((height, width, 3), dtype=mx.float32) + sum(
            mx.sum(value) for value in params.values()) * 0

    if not n:
        return empty_render()

    from mlx_gs.training import directional_mean

    selected = None
    has_selected = False

    @mx.custom_function
    def fork(world):
        return world, mx.stop_gradient(world)

    @fork.vjp
    def fork_vjp(_primals, cotangents, _outputs):
        ordinary, direct = cotangents
        if not has_selected:
            return ordinary
        return mx.where(mx.stop_gradient(selected)[:, None], direct, ordinary)

    ordinary_world, direct_world = fork(params["means"])
    # World position still receives the ordinary center and conic chain rules.
    # Shape gradients bypass that route and come from the direct pixel derivative.
    projection_input = {
        **params,
        "means": ordinary_world,
        "scales": mx.stop_gradient(params["scales"]),
        "quaternions": mx.stop_gradient(params["quaternions"]),
    }
    means, covariances, radii, visible, depths, colors = project(projection_input, camera)
    # Reject malformed projection arithmetic before the tile planner converts
    # coordinates or depth bins to integers. Saturation only fixes finite bins.
    extents = (mx.abs(means) + radii[:, None]) / TILE_SIZE
    valid = (mx.all(extents < 2**31) & mx.all(mx.isfinite(covariances))
             & mx.all(mx.isfinite(radii)) & mx.all(mx.isfinite(colors))
             & mx.all(mx.isfinite(depths)) & mx.isfinite(mx.max(depths) - mx.min(depths)))
    conics = inverse(covariances)
    if not bool((valid & mx.all(mx.isfinite(conics))).item()):
        raise ValueError("Invalid bounded projection for the saturated-key trainer")
    ids, offsets = tile_plan(means, radii, visible, depths, height, width)
    if not ids.size:
        return empty_render()
    a, b = covariances[:, 0, 0], covariances[:, 0, 1]
    c, d = covariances[:, 1, 0], covariances[:, 1, 1]
    clamped = mx.stop_gradient(visible & (a * d - b * c <= 1e-6))
    background = mx.zeros((3,), dtype=mx.float32)
    spec = mx.array([width, height, TILE_SIZE], dtype=mx.uint32)
    forward = forward_kernels()[0]
    pixels = height * width

    def raster_forward(m, q, o, c):
        return forward(
            inputs=[m, q, o, c, ids, offsets, background, spec],
            output_shapes=[(height, width, 3)], output_dtypes=[mx.float32],
            grid=(pixels, 1, 1), threadgroup=(min(pixels, 128), 1, 1),
        )[0]

    opacity = mx.sigmoid(params["opacities"])
    scales, quaternions = params["scales"], params["quaternions"]
    if directional:
        selected = directional_mean.eligibility(mx.stop_gradient(covariances), mx.stop_gradient(depths), clamped)
        has_selected = bool(mx.any(selected).item())
        if has_selected:
            @mx.custom_function
            def directional_raster(m, q, o, c, s, r, world):
                return raster_forward(m, q, o, c)

            @directional_raster.vjp
            def directional_vjp(primals, cotangent, _output):
                projected = primals[:6]
                local_inputs = {**projection_input, "means": primals[6]}
                baseline = _backward(projected, cotangent, local_inputs, camera, ids, offsets, spec, clamped)
                _, direct = directional_mean.pullback(
                    projected, cotangent, camera, ids, offsets, covariances, depths, clamped, selected=selected
                )
                return (*baseline, direct)

            return directional_raster(means, conics, opacity, colors, scales, quaternions, direct_world)

    @mx.custom_function
    def raster(m, q, o, c, scales, quaternions):
        return raster_forward(m, q, o, c)

    @raster.vjp
    def raster_vjp(primals, cotangent, _output):
        return _backward(primals, cotangent, projection_input, camera, ids, offsets, spec, clamped)

    return raster(means, conics, opacity, colors, scales, quaternions)
