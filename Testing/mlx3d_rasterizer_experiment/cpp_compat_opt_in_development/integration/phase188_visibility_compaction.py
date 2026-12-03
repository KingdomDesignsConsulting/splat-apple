"""Linear, order-preserving compaction of a GPU visibility mask."""


def scatter_kernel(mx):
    return mx.fast.metal_kernel(
        name="splat_visibility_compact",
        input_names=["visible", "prefix", "extent"],
        output_names=["original_indices"],
        source="""
            uint i = thread_position_in_grid.x;
            if (i < extent[0] && visible[i] != 0) {
                original_indices[prefix[i] - 1] = int(i);
            }
        """,
    )


def compact(mx, kernel, mask):
    """Return original indices, or None for the all-visible bypass."""
    if mask.ndim != 1 or mask.dtype != mx.bool_ or mask.size >= 2**31:
        raise ValueError("Visibility mask must be one-dimensional with signed indexing")
    count = mask.size
    if count == 0:
        return mx.array([], dtype=mx.int32), 0
    visible = mask.astype(mx.uint32)
    prefix = mx.cumsum(visible)
    kept = int(prefix[-1].item())
    if kept == count:
        return None, kept
    if kept == 0:
        return mx.array([], dtype=mx.int32), kept
    (indices,) = kernel(
        inputs=[visible, prefix, mx.array([count], dtype=mx.uint32)],
        output_shapes=[(kept,)],
        output_dtypes=[mx.int32],
        grid=(count, 1, 1),
        threadgroup=(min(count, 256), 1, 1),
    )
    return indices, kept
