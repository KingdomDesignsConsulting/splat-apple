"""Opt-in bounded planner with saturating 32-bit depth keys."""

DEPTH_MASK = (1 << 32) - 1


def tile_depth_keys(tile_ids, gaussian_ids, depths, *, xp):
    """Preserve the float32 depth bins, including ties, and saturate before packing."""
    z_min, z_max = xp.min(depths), xp.max(depths)
    depth_quant = ((depths[gaussian_ids] - z_min) / (z_max - z_min + 1e-6)
                   * DEPTH_MASK).astype(xp.uint64)
    # Float32 represents DEPTH_MASK as 2**32. The upper endpoint can round
    # to that value, so cap the integer before OR can modify a tile bit.
    depth_quant = xp.minimum(depth_quant, xp.array(DEPTH_MASK, dtype=xp.uint64))
    return (tile_ids.astype(xp.uint64) << 32) | depth_quant


def checked_interaction_count(total, capacity):
    if not 0 <= total <= capacity:
        raise MemoryError("Actual training tile list exceeds the two-million interaction budget")
    return total


def tile_plan(means, radii, visible, depths, height, width):
    """Expand the frozen clipped footprint and return stable tile-major interactions."""
    import mlx.core as mx

    from mlx_gs.training.bounded_tiles import MAX_INTERACTIONS, MAX_POINTS, TILE_SIZE, expansion

    n = means.shape[0]
    if not (0 < height <= 1024 and 0 < width <= 1024 and n <= MAX_POINTS):
        raise ValueError("Experimental population or image dimensions exceed bounds")
    cols = (width + TILE_SIZE - 1) // TILE_SIZE
    rows = (height + TILE_SIZE - 1) // TILE_SIZE
    tiles = cols * rows

    def empty_plan():
        return mx.array([], dtype=mx.int32), mx.zeros((tiles + 1,), dtype=mx.int32)

    if not n:
        return empty_plan()

    def edge(axis, sign, limit):
        return mx.clip(mx.floor((means[:, axis] + sign * radii) / TILE_SIZE).astype(mx.int32),
                       0, limit - 1)

    left, right = edge(0, -1, cols), edge(0, 1, cols)
    top, bottom = edge(1, -1, rows), edge(1, 1, rows)
    span = right - left + 1
    counts = span * (bottom - top + 1) * visible.astype(mx.int32)
    ends = mx.cumsum(counts)
    total = checked_interaction_count(int(ends[-1].item()), MAX_INTERACTIONS)
    if not total:
        return empty_plan()

    tile_ids, gaussian_ids = expansion()(
        inputs=[ends, left, top, span, mx.array([n, cols], dtype=mx.int32)],
        output_shapes=[(total,)] * 2, output_dtypes=[mx.int32] * 2,
        grid=(n, 1, 1), threadgroup=(min(n, 128), 1, 1),
    )
    indices = mx.argsort(tile_depth_keys(tile_ids, gaussian_ids, depths, xp=mx))
    per_tile = mx.zeros((tiles,), dtype=mx.int32).at[tile_ids].add(mx.ones_like(tile_ids))
    offsets = mx.concatenate([mx.zeros((1,), dtype=mx.int32), mx.cumsum(per_tile)])
    return mx.stop_gradient(gaussian_ids[indices]), mx.stop_gradient(offsets)
