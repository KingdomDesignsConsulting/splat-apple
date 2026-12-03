"""Separate M4 experiment with byte ranks for a measured high-resolution band."""
from functools import lru_cache
import hashlib
from pathlib import Path
import sys
from types import ModuleType

from mlx_gs.renderer import mlx3d_cpp_compat as api
from mlx_gs.renderer.experimental_m4 import ExperimentalM4Renderer, build_native

BASE_SHA = "56a2b0351f05eede765098267e2f9e114f40916136bcdd71a5fd4bbb91e31710"
SNAPSHOT_SHA = "a49953c1a18e84096ca08e5b386024cf17c8f524f740a0ba9e906516cc47b978"
MODULE = "mlx3d.splatting._splat_apple_rank8_fast"


def eligible(width, height, tiles, capacity):
    return ((width, height, tiles) == (2560, 1440, 14400)
            and 53_000_000 <= capacity <= 56_000_000)


def _rank8_for_frame(renderer, width, height, tiles, capacity):
    return (getattr(renderer, "enable_rank8", False)
            and renderer.tile_sort_impl == "auto"
            and renderer.duplicate_sort_mode == "auto"
            and renderer.tile_range_mode == "auto"
            and eligible(width, height, tiles, capacity))


def derive(source):
    """Build the candidate snapshot from the exact protected Fast source."""
    if hashlib.sha256(source).hexdigest() != BASE_SHA:
        raise ValueError("Rank8 derivation requires the exact protected source")
    text = source.decode("utf-8")
    definition = "def _radix_tile_argsort(keys, num_tiles):"
    clause = "else _radix_tile_argsort(keys, num_tiles) if use_radix"
    start = text.index(definition)
    end = text.index("def final_pass_plan", start)
    ordinary = text[start:end].replace(definition, "def _radix_tile_argsort(keys, num_tiles, *, rank8=False):")
    dtype = "output_dtypes=[mx.int32, mx.int32],"
    if ordinary.count(dtype) != 1 or text.count(clause) != 1:
        raise RuntimeError("Unexpected protected radix layout")
    ordinary = ordinary.replace(dtype, "output_dtypes=[mx.uint8 if rank8 else mx.int32, mx.int32],")
    return (text[:start] + ordinary + text[end:]).replace(
        clause, "else _radix_tile_argsort(keys, num_tiles, "
        "rank8=_rank8_for_frame(self, w, h, num_tiles, capacity)) if use_radix").encode("utf-8")


@lru_cache(maxsize=1)
def native_class():
    # The qualified adapter verifies the installed dependency and protected Fast.
    baseline = api._renderer_class()
    source = Path(sys.modules[baseline.__module__].__file__)
    candidate = derive(source.read_bytes())
    if hashlib.sha256(candidate).hexdigest() != SNAPSHOT_SHA:
        raise RuntimeError("Rank8 candidate snapshot identity differs")
    module = ModuleType(MODULE)
    module.__package__ = "mlx3d.splatting"
    module.__file__ = str(source.with_name("fast.rank8-experimental.py"))
    module._rank8_for_frame = _rank8_for_frame
    sys.modules[MODULE] = module
    try:
        exec(compile(candidate, module.__file__, "exec"), module.__dict__)
        return build_native(module.FastGaussianRenderer)
    except BaseException:
        sys.modules.pop(MODULE, None)
        raise


class Rank8M4Renderer(ExperimentalM4Renderer):
    """Explicit experimental renderer; all other workloads retain Phase 155 paths."""
    def __init__(self, gaussians, *, supported_device=False, **options):
        self._rank8 = supported_device is True
        super().__init__(gaussians, supported_device=supported_device, **options)

    def update(self, gaussians):
        if not self._rank8:
            return super().update(gaussians)
        scene = api._scene_args(gaussians)
        replacement = native_class()(
            **scene, geometry_policy="cpp_compat", alpha_mode="exponential", t_min=self.t_min,
            duplicate_sort_mode=self.duplicate_sort_mode, tile_range_mode=self.tile_range_mode,
            tile_sort_impl=self.tile_sort_impl)
        replacement.enable_rank8 = self._rank8
        replacement.use_adaptive_sort = self._adaptive
        replacement.selection = []
        previous = self._renderer
        if previous is not None:
            replacement._capacity = previous._capacity
        self._renderer = replacement
        self._pending = previous is not None
        self.last_reserve_reset = None
