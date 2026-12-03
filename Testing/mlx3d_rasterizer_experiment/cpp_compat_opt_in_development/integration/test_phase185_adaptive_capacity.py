"""CPU-only arithmetic and transaction tests of the adaptive preflight candidate."""
import ast
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from test_phase182_capacity_preflight import Native, SyntheticParent, load_candidate
from workload_budgets import WorkloadBudget, WorkloadLimitError, logical_bytes


def adaptive():
    path = Path(__file__).with_name("phase185_adaptive_capacity.py")
    tree = ast.parse(path.read_text())
    tree.body = [stmt for stmt in tree.body if not (
        isinstance(stmt, ast.ImportFrom)
        and stmt.module in {"mlx_gs.renderer.experimental_m4", "phase182_capacity_preflight"}
    )]
    namespace = load_candidate()
    namespace["ExperimentalM4Renderer"] = SyntheticParent
    exec(compile(tree, str(path), "exec"), namespace)
    return namespace


class AdaptiveCapacity(unittest.TestCase):
    def setUp(self):
        candidate = adaptive()
        self.plan = candidate["plan_capacity"]
        self.count = candidate["exact_projected_count"]
        self.renderer = object.__new__(candidate["AdaptivePreflightM4Renderer"])
        self.renderer._renderer = Native()
        self.renderer._renderer._frame_duplicate_count = None
        self.renderer._pending = True
        self.renderer._capacity_preflight = True
        self.renderer._workload_budget = None
        self.renderer.last_preflight = None
        self.view = SimpleNamespace(width=2560, height=1440)
        self.reads = []

        def reduce(mx, counts, tiles):
            count = counts.astype("int64")
            self.reads.append(count)
            return count

        candidate["exact_projected_count"] = reduce

        core = SimpleNamespace()
        stub = patch.dict(sys.modules, {"mlx": SimpleNamespace(core=core), "mlx.core": core})
        stub.start()
        self.addCleanup(stub.stop)

    def test_zero_and_exact_fit(self):
        self.assertEqual(self.plan(0, 100, 1, True, None), 100)
        self.assertEqual(self.plan(100, 100, 1, False, None), 100)

    def test_capacity_growth(self):
        self.assertEqual(self.plan(65_401_643, 54_436_542, 14400, True, None), 68_672_749)
        self.assertEqual(self.plan(100, 70, 1, False, None), 1149)

    def test_bounded_native_partials_and_exact_wide_result(self):
        core = SimpleNamespace(
            int64=np.int64, sum=lambda array,axis=None:np.sum(array,axis=axis,dtype=array.dtype),
            concatenate=np.concatenate,
        )
        for tiles,arr in (
            (14400, np.full(700041, 14400, dtype=np.int32)),
            (2**29, np.full(9, 2**29, dtype=np.int32)),
            (1, np.empty(0, dtype=np.int32)),
            (14400, np.array([1,2,3], dtype=np.int32)),
        ):
            with self.subTest(tiles=tiles,size=arr.size):
                self.assertEqual(self.count(core,arr,tiles), int(arr.sum(dtype=np.int64)))

    def test_invalid_inputs_and_headroom(self):
        for args in ((-1, 100, 1), (2**31, 100, 1), (2**31-1, 100, 1),
                     (10, 2**31, 1), (10, 100, 0), (True, 100, 1)):
            with self.subTest(args=args), self.assertRaises(OverflowError):
                self.plan(*args, True, None)

    def test_bytes_bound(self):
        slots = 68_672_749
        logical = sum(logical_bytes(slots, 14_400).values())
        inputs = (65_401_643, 54_436_542, 14400, True)
        self.assertEqual(self.plan(*inputs, WorkloadBudget(max_logical_bytes=logical)), slots)
        with self.assertRaises(WorkloadLimitError):
            self.plan(*inputs, WorkloadBudget(max_logical_bytes=logical-1))

    def test_budget_rejects_before_expansion_and_can_recover(self):
        self.renderer._workload_budget = WorkloadBudget(max_sorted_slots=60_000_000)
        with self.assertRaises(WorkloadLimitError):
            self.renderer._render_prepared(self.view, None)
        native = self.renderer._renderer
        self.assertTrue(self.renderer._pending)
        self.assertEqual(native._capacity, 54_436_542)
        self.assertEqual(native.shapes, [])
        self.assertNotIn("_composite", vars(native))
        self.renderer._workload_budget = None
        self.assertEqual(self.renderer._render_prepared(self.view, None), 68_672_749)
        self.assertEqual(native.shapes, [68_672_749])

    def test_simulated_allocation_failure(self):
        native = self.renderer._renderer
        native.fail = True
        with self.assertRaisesRegex(RuntimeError, "injected"):
            self.renderer._render_prepared(self.view, None)
        self.assertTrue(self.renderer._pending)
        self.assertEqual(native._capacity, 54_436_542)
        self.assertNotIn("_composite", vars(native))

    def test_warm_frames_and_explicit_modes_skip_preflight(self):
        self.renderer._render_prepared(self.view, None)
        self.renderer._render_prepared(self.view, None)
        self.assertEqual(self.reads, [65_401_643])
        self.assertIsNone(self.renderer.last_preflight)
        self.renderer._pending = True
        self.renderer._renderer.tile_sort_impl = "mlx"
        self.renderer._render_prepared(self.view, None)
        self.assertEqual(self.reads, [65_401_643])


if __name__ == "__main__":
    unittest.main()
