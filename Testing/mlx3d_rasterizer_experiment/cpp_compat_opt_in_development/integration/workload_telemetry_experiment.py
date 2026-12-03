"""Experimental Phase 155 wrapper with explicit exact budgets and host telemetry."""
from collections.abc import Mapping
import time

from mlx_gs.renderer.experimental_m4 import ExperimentalM4Renderer
from workload_budgets import WorkloadBudget,logical_bytes


class BudgetedM4Renderer(ExperimentalM4Renderer):
    def __init__(self,gaussians,*,budget=None,telemetry=False,**options):
        if budget is not None and not isinstance(budget,WorkloadBudget):
            raise TypeError("budget must be WorkloadBudget or None")
        self.budget=budget
        self.telemetry=telemetry is True
        self.last_workload=None
        super().__init__(gaussians,**options)

    def update(self,gaussians):
        if self.budget is not None:
            means=gaussians["means"] if isinstance(gaussians,Mapping) else gaussians.means
            if getattr(means,"ndim",0)>0:
                self.budget.check_scene(means.shape[0])
        super().update(gaussians)
        self.last_workload=None

    def _render_prepared(self,camera,background):
        if self.budget is None and not self.telemetry:
            return super()._render_prepared(camera,background)
        frame=self._renderer
        guard=self.budget
        if guard is not None:
            guard.check_image(camera.width,camera.height)
        original=frame._composite
        def preflight(xy,conic,rgb,order,offsets,counts,bbox,bg,total,w,h,tiles_x,tiles_y,tiles):
            slots=max(frame._frame_duplicate_count,1) if frame._frame_duplicate_count is not None else frame._capacity
            guard.check_sort(slots,tiles)
            if guard.max_duplicates is not None:
                import mlx.core as mx
                guard.check_duplicates(int(mx.sum(counts.astype(mx.int64)).item()))
            return original(xy,conic,rgb,order,offsets,counts,bbox,bg,total,w,h,tiles_x,tiles_y,tiles)
        start=time.perf_counter()
        if guard is not None:
            frame._composite=preflight
        try:
            image=super()._render_prepared(camera,background)
        finally:
            if guard is not None:
                del frame._composite
        if self.telemetry:
            tiles=((camera.width+15)//16)*((camera.height+15)//16)
            counts=dict(frame.last_frame_counts) if frame.n else {}
            stats=logical_bytes(counts.get("sorted",0),tiles)
            self.last_workload=dict(gaussians=frame.n,tiles=tiles,counts=counts,
                reserve_for_next=frame._capacity,logical_components_bytes=stats,
                requested_routes=self.last_sort_decisions,render_call_ms=(time.perf_counter()-start)*1000)
        return image
