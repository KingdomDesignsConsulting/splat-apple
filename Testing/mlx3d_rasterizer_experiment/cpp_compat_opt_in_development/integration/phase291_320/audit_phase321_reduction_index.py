"""Audit Phase 321's bounded Gaussian reduction index using NumPy only."""

import numpy as np


CASES = ((1, 0), (1, 256), (17, 251), (4096, 135_712), (100_000, 2_000_000))


def audit():
    rng = np.random.default_rng(321)
    for population, count in CASES:
        ids = rng.integers(0, population, count, dtype=np.int32)
        positions = np.arange(count, dtype=np.uint64)
        keys = (ids.astype(np.uint64) << np.uint64(32)) | positions
        order = np.argsort(keys)
        expected = np.argsort(ids, kind="stable")
        np.testing.assert_array_equal(order, expected)
        np.testing.assert_array_equal(keys >> np.uint64(32), ids)
        np.testing.assert_array_equal(keys & np.uint64(0xFFFFFFFF), positions)
        assert np.unique(keys).size == count

        sorted_ids = ids[order]
        rows = set(rng.integers(0, population, min(population, 1000)).tolist())
        for row in rows | {0, population - 1}:
            left, right = 0, count
            while left < right:
                middle = left + (right - left) // 2
                if ids[order[middle]] < row:
                    left = middle + 1
                else:
                    right = middle
            while right < count and ids[order[right]] == row:
                right += 1
            assert (left, right) == (
                np.searchsorted(sorted_ids, row, side="left"),
                np.searchsorted(sorted_ids, row, side="right"),
            )
        print(f"population={population} interactions={count} keys and gather ranges passed")


if __name__ == "__main__":
    audit()
