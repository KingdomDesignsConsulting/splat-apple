"""Experimental QHD replacement preflight around the protected Phase 155 renderer."""
from time import perf_counter

from mlx_gs.renderer.experimental_m4 import ExperimentalM4Renderer

INDEX_LIMIT = 2**31 - 1


def capacity_for(needed, inherited, adaptive):
    if not 0 <= needed <= INDEX_LIMIT:
        raise OverflowError("Projected duplicate count exceeds signed 32-bit indexing")
    if needed <= inherited:
        return inherited
    # Same growth formulas as native retry. Reject if native signed indexing
    # cannot represent the headroom itself.
    capacity = needed * 105 // 100 + 1024 if adaptive else needed * 5 // 4 + 1024
    if capacity > INDEX_LIMIT:
        raise OverflowError("Required duplicate capacity exceeds signed 32-bit indexing")
    return capacity


class PreflightM4Renderer(ExperimentalM4Renderer):
    """Hold the reserve exactly as Phase 155 does until a QHD replacement."""
    def __init__(self, gaussians, *, supported_device=False, **options):
        self._preflight_enabled = supported_device is True
        self.last_preflight = None
        super().__init__(gaussians, supported_device=supported_device, **options)

    def update(self, gaussians):
        super().update(gaussians)
        self.last_preflight = None

    def _render_prepared(self, camera, background):
        frame = self._renderer
        eligible = (self._preflight_enabled and self._pending and frame.n > 4096
                    and frame._capacity >= 2**22 and (camera.width, camera.height) == (2560, 1440)
                    and frame.duplicate_sort_mode == frame.tile_sort_impl == frame.tile_range_mode == "auto")
        if not eligible:
            image = super()._render_prepared(camera, background)
            self.last_preflight = None
            return image

        original = frame._composite
        observation = None

        def before_expansion(xy, conic, rgb, order, offsets, counts, bbox,
                             bg, total, w, h, tiles_x, tiles_y, tiles):
            nonlocal observation
            if observation is None:
                import mlx.core as mx
                start = perf_counter()
                needed = int(mx.sum(counts.astype(mx.int64)).item())
                current = frame._capacity
                selected = capacity_for(needed, current, frame._use_adaptive_capacity(needed))
                frame._capacity = selected
                observation = dict(active=needed, before=current, after=selected,
                                   ms=(perf_counter() - start) * 1000)
            return original(xy, conic, rgb, order, offsets, counts, bbox,
                            bg, total, w, h, tiles_x, tiles_y, tiles)

        frame._composite = before_expansion
        try:
            image = super()._render_prepared(camera, background)
        finally:
            del frame._composite
        self.last_preflight = observation
        return image
