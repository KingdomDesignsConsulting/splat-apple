"""CPU witness for frozen float32 depth packing and audit of saved M4 lists."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from mlx_gs.training import gradient_reference, practical_checkpoint

DEPTH_MASK = np.uint64(0xFFFFFFFF)
PAD = np.float32(1e-6)
TILE = 16


def depth_keys(tile_ids, gaussians, depth):
    """Evaluate the exact dtype boundaries implicit in the frozen MLX expression."""
    low, high = np.min(depth), np.max(depth)
    span = high - low
    padded = span + PAD
    quantized = ((depth[gaussians] - low) / padded * np.float32(DEPTH_MASK)).astype(np.uint64)
    upper = tile_ids.astype(np.uint64) << np.uint64(32)
    original = upper | quantized
    saturated = upper | np.minimum(quantized, DEPTH_MASK)
    return original, saturated, quantized


def tile_expansion(means, radii, depths, width, height):
    cols = (width + TILE - 1) // TILE
    rows = (height + TILE - 1) // TILE
    limits = np.array([cols - 1, rows - 1])
    low = np.clip(np.floor((means - radii[:, None]) / TILE).astype(np.int64), 0, limits)
    high = np.clip(np.floor((means + radii[:, None]) / TILE).astype(np.int64), 0, limits)
    tiles, points = [], []
    for index in np.flatnonzero(depths > .01):
        x0, y0 = low[index]
        x1, y1 = high[index]
        yy, xx = np.mgrid[y0:y1 + 1, x0:x1 + 1]
        tiles.extend((yy * cols + xx).ravel())
        points.extend([index] * yy.size)
    tile_ids, gaussians = (np.array(v, dtype=np.int64) for v in (tiles, points))
    offsets = np.r_[0, np.cumsum(np.bincount(tile_ids, minlength=rows * cols))]
    return tile_ids, gaussians, offsets


def witness():
    # The near point is the first Gaussian, but its tile is second in tile order.
    means = np.array([[24, 8], [8, 8]], dtype=np.float32)
    radii = np.ones(2, dtype=np.float32)
    depth = np.array([1, 40], dtype=np.float32)
    tile_ids, gaussians, offsets = tile_expansion(means, radii, depth, 32, 16)
    before, after, depths = depth_keys(tile_ids, gaussians, depth)
    np.testing.assert_array_equal(depths, [0, 2**32])
    np.testing.assert_array_equal(gaussians[np.argsort(before, kind="stable")], [0, 1])
    np.testing.assert_array_equal(gaussians[np.argsort(after, kind="stable")], [1, 0])

    old_order = gaussians[np.argsort(before, kind="stable")]
    new_order = gaussians[np.argsort(after, kind="stable")]
    values = (
        means, np.broadcast_to(.25 * np.eye(2), (2, 2, 2)), np.full((2, 1), .8),
        np.array([[0., 1., 0.], [1., 0., 0.]]), np.zeros(3),
    )
    cotangent = np.zeros((16, 32, 3))
    cotangent[8, 8, 0], cotangent[8, 24, 1] = -.17, .19
    images, derivatives = [], []
    for order in (old_order, new_order):
        def render(sample):
            return gradient_reference.render(sample, order, offsets, 16, 32, TILE)
        images.append(render(values))
        derivatives.append(gradient_reference.difference(
            lambda sample: float(np.sum(render(sample) * cotangent)), values)[3])
    assert not np.any(images[0]) and not np.any(derivatives[0])
    assert np.max(images[1]) > .5 and np.max(np.abs(derivatives[1])) > .1

    # The odd tile's index stays unchanged, but the far point sorts as depth zero.
    odd_tiles = np.ones(3, dtype=np.int64)
    odd_depths = np.array([1, 40, 20], np.float32)
    odd_before, odd_after, _ = depth_keys(odd_tiles, np.arange(3), odd_depths)
    np.testing.assert_array_equal(np.argsort(odd_before, kind="stable"), [0, 1, 2])
    np.testing.assert_array_equal(np.argsort(odd_after, kind="stable"), [0, 2, 1])

    # Even though it never expands, an invisible point contributes to both extrema.
    invisible = np.array([1, 2, -(2**40)], dtype=np.float32)
    _, _, with_invisible = depth_keys(tile_ids, gaussians, invisible)
    _, _, without_invisible = depth_keys(tile_ids, gaussians, invisible[:2])
    np.testing.assert_array_equal(with_invisible, [2**32, 2**32])
    assert np.all(without_invisible <= DEPTH_MASK)

    boundary = np.array([np.nextafter(np.float32(32), np.float32(0)), 32], dtype=np.float32)
    assert np.array_equal(boundary + PAD == boundary, [False, True])
    return {
        "even_tile_witness": {
            "depth_span": 39, "allocated_offsets": offsets.tolist(), "gaussian_to_tile": tile_ids.tolist(),
            "original_packed_keys": before.tolist(), "corrected_packed_keys": after.tolist(),
            "original_sorted_gaussians": old_order.tolist(),
            "corrected_sorted_gaussians": new_order.tolist(),
            "cpu_forward_max_rgb": [float(np.max(image)) for image in images],
            "cpu_signed_vjp_max_abs_color_derivative": [float(np.max(np.abs(g))) for g in derivatives],
        },
        "odd_tile_witness": {
            "depths_in_source_order": odd_depths.tolist(),
            "original_sorted_gaussians": np.argsort(odd_before, kind="stable").tolist(),
            "corrected_sorted_gaussians": np.argsort(odd_after, kind="stable").tolist(),
        },
        "invisible_depth_witness": {
            "depths": invisible.tolist(), "visible_quantized_with_invisible": with_invisible.tolist(),
            "visible_quantized_without_invisible": without_invisible.tolist(),
        },
        "rounding_boundary": {"spans": boundary.tolist(), "padded_spans": (boundary + PAD).tolist()},
    }


def capture_audit(capture, checkpoint, identity):
    _, state = practical_checkpoint.load(checkpoint, identity)
    means3d = state["parameter_means"]
    homogeneous = np.column_stack([means3d, np.ones(len(means3d), np.float32)])
    with np.load(capture, allow_pickle=False) as saved:
        assert int(saved["tile_size"]) == TILE
        depth = (homogeneous @ saved["W2C"].T)[:, 2]
        covariance = saved["cov"]
        a, b, c, d = (covariance[:, i, j] for i, j in np.ndindex(2, 2))
        half_trace = np.float32(.5) * (a + d)
        discriminant = half_trace**2 - (a*d - b*c)
        eigenvalue = half_trace + np.sqrt(np.maximum(np.float32(1e-10), discriminant))
        radii = np.clip(np.ceil(np.float32(3) * np.sqrt(np.maximum(np.float32(1e-10), eigenvalue))), 0, 1000)
        height, width = saved["rgb"].shape[:2]
        tile_ids, gaussians, offsets = tile_expansion(saved["means"], radii, depth, width, height)
        before, after, q = depth_keys(tile_ids, gaussians, depth)
        seen = saved["ids"]
        seen_offsets = saved["offsets"]
        count_match = bool(np.array_equal(offsets, seen_offsets))
        order = np.argsort(before, kind="stable")
        model = gaussians[order]
        same_membership = count_match and all(
            np.array_equal(np.sort(seen[lo:hi]), np.sort(model[lo:hi]))
            for lo, hi in zip(offsets[:-1], offsets[1:]))
        # Count tied pairs within groups by duplicate positions, avoiding exposing geometry.
        adjacent = before[order]
        span = np.float32(depth.max() - depth.min())
        return {
            "capture_sha256": sha256(capture.read_bytes()).hexdigest(),
            "checkpoint_sha256": sha256(checkpoint.read_bytes()).hexdigest(),
            "camera_depth_span_cpu_f32": float(span),
            "padded_span_cpu_f32": float(span + PAD),
            "visible_gaussians": int(np.count_nonzero(depth > .01)),
            "invisible_gaussians": int(np.count_nonzero(depth <= .01)),
            "minimum_depth_visible": bool(depth.min() > .01),
            "maximum_depth_visible": bool(depth.max() > .01),
            "observed_interactions": int(seen.size),
            "model_interactions": int(before.size),
            "modeled_depth_overflows": int(np.count_nonzero(q > DEPTH_MASK)),
            "modeled_tile_field_spills": int(np.count_nonzero((before >> np.uint64(32)) != tile_ids)),
            "modeled_equal_key_adjacencies": int(np.count_nonzero(adjacent[1:] == adjacent[:-1])),
            "captured_offsets_equal_cpu_model": count_match,
            "captured_tile_memberships_equal_cpu_model": same_membership,
            "captured_id_order_equal_cpu_model": bool(np.array_equal(seen, model)),
            "saturating_preserves_modeled_keys": bool(np.array_equal(before, after)),
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original", nargs=4, action="append", default=[],
                        metavar=("CASE", "CAPTURE", "CHECKPOINT", "IDENTITY"))
    args = parser.parse_args()
    result = {"numpy": np.__version__, **witness(),
              "retained_captures": {label: capture_audit(Path(capture), Path(checkpoint), identity)
                                    for label, capture, checkpoint, identity in args.original}}
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
