"""Opt-in deterministic SH0 training with saturated 32-bit tile-depth keys.

This derived Python wiring leaves the historical Phase 321 module intact.
Its Metal kernels, fixed-order reductions, Adam update, codec and population
transactions are the existing implementation. One corrected interaction list
is captured by both sides of the custom VJP.
"""
import mlx.core as mx

from mlx_gs.renderer.projected_metal import kernels as forward_kernels
from mlx_gs.renderer.rasterizer import TILE_SIZE
from mlx_gs.training.adaptive_session import AdaptiveSession
from mlx_gs.training.bounded_tiles import MAX_POINTS
from mlx_gs.training.bounded_tiles_keyfix import tile_plan
from mlx_gs.training.deterministic_shape import _backward
from mlx_gs.training.differentiable import FIELDS, inverse, project
from mlx_gs.training.keyfix_identity import require_identity
from mlx_gs.training.practical_session import PracticalSession
from mlx_gs.training.separable_loss import loss_for


def render(params, camera, *, directional=False):
    """Render SH0 with the corrected tile plan shared by forward and backward."""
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

    # World position still receives the ordinary center and conic chain rules.
    # Shape gradients bypass that route and come from the direct pixel derivative.
    projection_input = {
        **params,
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
        from mlx_gs.training import directional_mean

        selected = directional_mean.eligibility(mx.stop_gradient(covariances), mx.stop_gradient(depths), clamped)
        if bool(mx.any(selected).item()):
            @mx.custom_function
            def directional_raster(m, q, o, c, s, r, world_means):
                return raster_forward(m, q, o, c)

            @directional_raster.vjp
            def directional_vjp(primals, cotangent, _output):
                projected = primals[:6]
                world_means = primals[6]
                local_inputs = {**projection_input, "means": world_means}
                d_m, d_q, d_o, d_c, d_s, d_r = _backward(
                    projected, cotangent, local_inputs, camera, ids, offsets, spec, clamped
                )

                def original_geometry(world):
                    center, covariance, *_ = project({**local_inputs, "means": world}, camera)
                    return center, inverse(covariance)

                _, (ordinary_world,) = mx.vjp(original_geometry, [world_means], [d_m, d_q])
                mask, direct_world = directional_mean.pullback(
                    projected, cotangent, camera, ids, offsets, covariances, depths, clamped, selected=selected
                )
                # Select after accumulating the complete original position VJP.
                world = mx.where(mask[:, None], direct_world, ordinary_world)
                return mx.zeros_like(d_m), mx.zeros_like(d_q), d_o, d_c, d_s, d_r, world

            return directional_raster(mx.stop_gradient(means), mx.stop_gradient(conics),
                                      opacity, colors, scales, quaternions, params["means"])

    @mx.custom_function
    def raster(m, q, o, c, scales, quaternions):
        return raster_forward(m, q, o, c)

    @raster.vjp
    def raster_vjp(primals, cotangent, _output):
        return _backward(primals, cotangent, projection_input, camera, ids, offsets, spec, clamped)

    return raster(means, conics, opacity, colors, scales, quaternions)


class _KeyfixAdaptiveSession(AdaptiveSession):
    """Supply the experimental render objective to the practical population policy."""

    def _render(self, params, camera):
        return render(params, camera)

    def step(self, target, camera):
        snapshots = {
            name: {key: dict(value) if isinstance(value, dict) else value
                   for key, value in optimizer.state.items()}
            for name, optimizer in self.optimizers.items()
        }

        def objective(params):
            image = self._render(params, camera)
            return loss_for(image, target), image

        # Match AdaptiveSession's commit/rollback semantics and leave the selected
        # implementation's source hash intact.
        try:
            (loss, image), gradients = mx.value_and_grad(objective)(self.params)
            updated = {
                name: self.optimizers[name].apply_gradients(
                    {name: gradients[name]}, {name: self.params[name]}
                )[name] for name in FIELDS
            }
            states = [optimizer.state for optimizer in self.optimizers.values()]
            checked = [loss, image, *updated.values(), *gradients.values()]
            checked.extend(optimizer.state[name][moment]
                           for name, optimizer in self.optimizers.items()
                           for moment in ("m", "v"))
            finite = mx.all(mx.stack([mx.all(mx.isfinite(array)) for array in checked]))
            mx.eval(updated, loss, image, gradients, states, finite)
            if not finite.item():
                raise FloatingPointError("Nonfinite deterministic-shape training state")
        except BaseException:
            for name, snapshot in snapshots.items():
                self.optimizers[name].state = snapshot
            raise
        self.params = updated
        self.steps += 1
        return loss, image, gradients


class KeyfixShapeSession(PracticalSession, _KeyfixAdaptiveSession):
    """Use the v2 codec and original population policy under a backend-bound identity."""

    def __init__(self, params, identity, policy, sampler_order, seed):
        require_identity(identity)
        super().__init__(params, identity, policy, sampler_order, seed)

    @classmethod
    def load(cls, path, identity):
        require_identity(identity)
        return super().load(path, identity)
