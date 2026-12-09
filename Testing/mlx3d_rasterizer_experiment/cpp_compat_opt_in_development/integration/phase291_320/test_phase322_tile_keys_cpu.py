"""Exercise tile key packing and the pre-expansion cap without importing MLX."""
import sys
from pathlib import Path
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[5]))
from mlx_gs.training.bounded_tiles_keyfix import checked_interaction_count, tile_depth_keys


def frozen_keys(tiles, gaussians, depths):
    low, high = depths.min(), depths.max()
    depth_bits = ((depths[gaussians] - low) / (high - low + 1e-6) * 0xFFFFFFFF).astype(np.uint64)
    return (tiles.astype(np.uint64) << 32) | depth_bits


def stable_order(keys):
    return np.argsort(keys, kind="stable")


class Phase322TileKeys(unittest.TestCase):
    def test_endpoint_cannot_spill_from_even_tile_into_next_tile(self):
        tiles = np.array([1, 0], dtype=np.int32)
        gaussians = np.arange(2, dtype=np.int32)
        depths = np.array([1, 40], dtype=np.float32)
        frozen = frozen_keys(tiles, gaussians, depths)
        corrected = tile_depth_keys(tiles, gaussians, depths, xp=np)

        np.testing.assert_array_equal(frozen, [2**32, 2**32])
        np.testing.assert_array_equal(stable_order(frozen), [0, 1])
        np.testing.assert_array_equal(corrected, [2**32, 2**32 - 1])
        np.testing.assert_array_equal(tiles[stable_order(corrected)], [0, 1])

    def test_endpoint_cannot_wrap_to_near_depth_in_odd_tile(self):
        tiles = np.array([1, 1], dtype=np.int32)
        gaussians = np.arange(2, dtype=np.int32)
        depths = np.array([40, 1], dtype=np.float32)
        frozen = frozen_keys(tiles, gaussians, depths)
        corrected = tile_depth_keys(tiles, gaussians, depths, xp=np)

        np.testing.assert_array_equal(stable_order(frozen), [0, 1])
        np.testing.assert_array_equal(corrected, [2**33 - 1, 2**32])
        np.testing.assert_array_equal(gaussians[stable_order(corrected)], [1, 0])

    def test_multiple_rounded_endpoints_preserve_tile_and_tie_order(self):
        tiles = np.array([0, 2, 0, 2], dtype=np.int32)
        gaussians = np.array([0, 0, 1, 1], dtype=np.int32)
        # An invisible depth can establish the minimum used by normalization.
        depths = np.array([1, 2, -(2**40)], dtype=np.float32)
        frozen = frozen_keys(tiles, gaussians, depths)
        corrected = tile_depth_keys(tiles, gaussians, depths, xp=np)

        np.testing.assert_array_equal(frozen >> 32, [1, 3, 1, 3])
        np.testing.assert_array_equal(corrected >> 32, tiles)
        np.testing.assert_array_equal(gaussians[stable_order(corrected)], [0, 1, 0, 1])
        self.assertEqual(int(corrected[0]), int(corrected[2]))
        self.assertEqual(int(corrected[1]), int(corrected[3]))

    def test_normal_frozen_key_and_sort_parity(self):
        rng = np.random.default_rng(322)
        depths = rng.uniform(1, 7, size=1024).astype(np.float32)
        depths[1] = depths[0]
        gaussians = np.r_[np.array([0, 1], dtype=np.int32), rng.integers(2, 1024, size=4096)]
        tiles = np.r_[np.array([0, 0], dtype=np.int32), rng.integers(0, 4096, size=4096)]

        frozen = frozen_keys(tiles, gaussians, depths)
        corrected = tile_depth_keys(tiles, gaussians, depths, xp=np)
        np.testing.assert_array_equal(frozen >> 32, tiles)
        np.testing.assert_array_equal(frozen, corrected)
        np.testing.assert_array_equal(stable_order(frozen), stable_order(corrected))
        self.assertEqual(corrected[0], corrected[1])

    def test_pre_expansion_cap_is_inclusive_and_rejects_invalid_counts(self):
        limit = 2_000_000
        self.assertEqual(checked_interaction_count(0, limit), 0)
        self.assertEqual(checked_interaction_count(limit, limit), limit)
        with self.assertRaises(MemoryError):
            checked_interaction_count(limit + 1, limit)
        with self.assertRaises(MemoryError):
            checked_interaction_count(-1, limit)


if __name__ == "__main__":
    unittest.main()
