"""Explicit M4 forward-rendering candidate; the ordinary adapter stays independent."""
from . import mlx3d_cpp_compat as api

SCATTER = "selective_final3_scatter512"

def choose_sort(width, height, tiles, slots):
    return SCATTER if ((width, height, tiles) == (1920, 1080, 8160)
                       and 32_000_000 <= slots <= 34_000_000) else "auto"

def should_reset(n, width, height, slots):
    return 0 < n <= 4096 and width > 0 and height > 0 and width * height <= 230400 and slots >= 2**22

def build_native(base):
    class M4Native(base):
        def _composite(self, xy, conic_opac, rgbh, order, offsets, counts, bbox,
                       background, total, w, h, tiles_x, tiles_y, num_tiles):
            original = self.tile_sort_impl
            active = self._frame_duplicate_count
            slots = max(active, 1) if active is not None else self._capacity
            selected = (choose_sort(w,h,num_tiles,slots)
                        if original == "auto" and self.use_adaptive_sort else original)
            self.selection.append((selected, slots, num_tiles))
            self.tile_sort_impl = selected
            try:
                return super()._composite(xy, conic_opac, rgbh, order, offsets, counts, bbox,
                                          background, total, w, h, tiles_x, tiles_y, num_tiles)
            finally:
                self.tile_sort_impl = original
    return M4Native

class ExperimentalM4Renderer(api.PersistentCppCompatRenderer):
    """Explicit opt-in with independently switchable sort and transition policies."""

    def __init__(self, gaussians, *, supported_device=False, adaptive_sort=True,
                 reserve_reset=True, **options):
        self._adaptive = supported_device is True and adaptive_sort is True
        self._reset = supported_device is True and reserve_reset is True
        self._pending = False
        self.last_reserve_reset = None
        super().__init__(gaussians, **options)

    def update(self, gaussians):
        args = api._scene_args(gaussians)
        replacement = build_native(api._renderer_class())(
            **args, geometry_policy="cpp_compat", alpha_mode="exponential", t_min=self.t_min,
            duplicate_sort_mode=self.duplicate_sort_mode, tile_range_mode=self.tile_range_mode,
            tile_sort_impl=self.tile_sort_impl)
        replacement.use_adaptive_sort = self._adaptive
        replacement.selection = []
        previous = self._renderer
        if previous is not None:
            replacement._capacity = previous._capacity
        self._renderer = replacement
        self._pending = previous is not None
        self.last_reserve_reset = None

    @property
    def last_sort_decisions(self):
        return [{"mode": mode, "capacity": slots, "tiles": tiles}
                for mode, slots, tiles in self._renderer.selection]

    def _render_prepared(self, camera, background):
        frame = self._renderer
        before = frame._capacity
        reset = (self._reset and self._pending and frame.tile_sort_impl == "auto"
                 and frame.duplicate_sort_mode == "auto" and frame.tile_range_mode == "auto"
                 and should_reset(frame.n,camera.width,camera.height,before))
        prior_selection, prior_counts = frame.selection, frame.last_frame_counts
        frame.selection = []
        if reset:
            frame._capacity = 0
        try:
            image = frame.render(camera, background=background)["image"]
        except BaseException:
            frame._capacity = before
            frame.selection = prior_selection
            frame.last_frame_counts = prior_counts
            raise
        self._pending = False
        self.last_reserve_reset = dict(applied=bool(reset), capacity_before=before,
                                      gaussians=frame.n, width=camera.width, height=camera.height)
        return image

    def render(self, camera, background=None):
        return self._render_prepared(api._camera(camera), api._background(background))
