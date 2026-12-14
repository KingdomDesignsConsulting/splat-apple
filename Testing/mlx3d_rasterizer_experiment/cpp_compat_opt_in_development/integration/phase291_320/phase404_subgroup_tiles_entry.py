"""Private explicit opt-in for compact loss plus the Phase 401 tile shader."""

from functools import lru_cache
from hashlib import sha256
import sys
from unittest.mock import patch

from mlx_gs import prepared_train_compact_loss as compact

TILE_SHA256 = "fa1b608ae8f8564058569035fc9491190f05e0f970165f0f4ffa7eace20991ca"
HEADER_SHA256 = "275a0d6905a5f0d71c6983b8ea8c1acb3881d805d6975f2112547a78f8a34375"


def verified_shader():
    from mlx_gs.training.subgroup_tiles_experimental import HEADER, TILE_SOURCE

    if (type(TILE_SOURCE) is not str or type(HEADER) is not str
            or sha256(TILE_SOURCE.encode("utf-8")).hexdigest() != TILE_SHA256
            or sha256(HEADER.encode("utf-8")).hexdigest() != HEADER_SHA256):
        raise ValueError("Installed Phase 401 subgroup shader or Metal header differs")
    return TILE_SOURCE, HEADER


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    if any(flag in args for flag in ("-h", "--help")):
        return compact.main(args)
    validate = "--validate-only" in args
    try:
        if not validate:
            compact.inherited_lease()
        tile_source, header = verified_shader()
    except (OSError, ValueError, RuntimeError) as error:
        print(f"Subgroup tiles preflight failed: {error}", file=sys.stderr)
        return 1
    if validate:
        return compact.main(args)

    import mlx.core as mx
    from mlx_gs.training import deterministic_shape as shape, deterministic_shape_keyfix as keyfix
    compact.require(keyfix._backward is shape._backward and shape._backward.__globals__ is vars(shape),
                    "Installed corrected backward no longer resolves the scoped kernel factory")
    original = shape.backward_kernels

    @lru_cache(maxsize=1)
    def subgroup_kernels():
        compact.inherited_lease()
        factor, _, reducer = original()
        tiles = mx.fast.metal_kernel("splat_phase401_subgroup_liveness_tiles",
            ["means", "conics", "opacity", "colors", "ids", "offsets", "cotangent", "factors", "clamped", "spec"],
            ["partials"], tile_source, header=header)
        return factor, tiles, reducer

    with patch.object(shape, "backward_kernels", subgroup_kernels):
        return compact.main(args)


if __name__ == "__main__":
    sys.exit(main())
