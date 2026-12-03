"""Opt-in, transaction-scoped duplicate-capacity planning for the M4 candidate."""
from collections.abc import Mapping
from time import perf_counter

from mlx_gs.renderer.experimental_m4 import ExperimentalM4Renderer
from phase182_capacity_preflight import INDEX_LIMIT, capacity_for
from workload_budgets import WorkloadBudget


def exact_projected_count(mx, counts, tile_count):
    """Widen bounded partial sums instead of allocating an int64 per Gaussian."""
    if not 0 < tile_count <= INDEX_LIMIT:
        raise OverflowError("Tile count exceeds signed indexing")
    if counts.size == 0:
        return 0
    # The protected geometry kernel emits at most one duplicate per tile per
    # Gaussian. Limit the native int32 partial sums before the final int64 sum.
    block = min(1024, INDEX_LIMIT//tile_count)
    prefix = counts.size//block*block
    parts = []
    if prefix:
        groups = counts[:prefix].reshape((-1, block))
        parts.append(mx.sum(groups, axis=1).astype(mx.int64))
    if prefix != counts.size:
        parts.append(counts[prefix:].astype(mx.int64))
    widened = parts[0] if len(parts)==1 else mx.concatenate(parts)
    return int(mx.sum(widened).item())


def plan_capacity(needed, inherited, tile_count, adaptive, budget):
    """Validate the native growth target before the first expansion starts."""
    if type(needed) is not int or not 0 <= needed <= INDEX_LIMIT:
        raise OverflowError("Projected duplicate count exceeds signed indexing")
    if not 0 < inherited <= INDEX_LIMIT or not 0 < tile_count <= INDEX_LIMIT:
        raise OverflowError("Capacity or tile count exceeds signed indexing")
    if budget is not None:
        budget.check_duplicates(needed)
    selected = capacity_for(needed, inherited, adaptive)
    if budget is not None:
        budget.check_sort(selected, tile_count)
    return selected


class AdaptivePreflightM4Renderer(ExperimentalM4Renderer):
    """Apply an exact QHD replacement preflight and optional caller work limits."""

    def __init__(self, gaussians, *, supported_device=False, capacity_preflight=False,
                 budget=None, **options):
        if budget is not None and not isinstance(budget, WorkloadBudget):
            raise TypeError("budget must be WorkloadBudget or None")
        self._capacity_preflight = supported_device is True and capacity_preflight is True
        self._workload_budget = budget
        self.last_preflight = None
        super().__init__(gaussians, supported_device=supported_device, **options)

    def update(self, gaussians):
        if self._workload_budget is not None:
            means = gaussians.get("means") if isinstance(gaussians, Mapping) else getattr(gaussians, "means", None)
            if getattr(means, "ndim", 0) > 0:
                self._workload_budget.check_scene(means.shape[0])
        super().update(gaussians)
        self.last_preflight = None

    def _render_prepared(self, camera, background):
        native = self._renderer
        budget = self._workload_budget
        eligible = (
            self._capacity_preflight and self._pending and native.n > 4096
            and native._capacity >= 2**22 and (camera.width, camera.height) == (2560, 1440)
            and native.duplicate_sort_mode == native.tile_sort_impl == native.tile_range_mode == "auto"
        )
        if budget is not None:
            budget.check_image(camera.width, camera.height)
        guarded = budget is not None and any(limit is not None for limit in (
            budget.max_duplicates, budget.max_sorted_slots, budget.max_logical_bytes
        ))
        if not eligible and not guarded:
            image = super()._render_prepared(camera, background)
            self.last_preflight = None
            return image

        composite = native._composite
        planned = False
        observation = None

        def before_expansion(xy, conic, rgb, order, offsets, counts, bbox, bg, total,
                             w, h, tiles_x, tiles_y, tiles):
            nonlocal planned, observation
            if not planned:
                import mlx.core as mx
                start = perf_counter()
                # Native total is int32. Observe exact geometry even for workloads
                # whose theoretical duplicate count could wrap native arithmetic.
                needed = exact_projected_count(mx, counts, tiles)
                inherited = native._capacity
                explicit = native._frame_duplicate_count
                if explicit is None:
                    selected = plan_capacity(needed, inherited, tiles,
                                             native._use_adaptive_capacity(needed), budget)
                else:
                    budget.check_duplicates(needed)
                    budget.check_sort(max(explicit, 1), tiles)
                    selected = inherited
                if eligible:
                    native._capacity = selected
                    observation = dict(active=needed, before=inherited, after=selected,
                                       ms=(perf_counter()-start)*1000)
                planned = True
            return composite(xy, conic, rgb, order, offsets, counts, bbox, bg, total,
                             w, h, tiles_x, tiles_y, tiles)

        native._composite = before_expansion
        try:
            image = super()._render_prepared(camera, background)
        finally:
            del native._composite
        self.last_preflight = observation
        return image
