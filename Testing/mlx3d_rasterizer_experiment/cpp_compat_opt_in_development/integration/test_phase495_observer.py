"""Synthetic CPU dispatch checks. No native imports or retained targets."""
from contextlib import ExitStack
from types import ModuleType, SimpleNamespace
import sys
import unittest
from unittest.mock import patch

from phase291_320 import phase495_observer as observer

baseline, subgroup, profile = observer.baseline, observer.subgroup, observer.profile


class ObserverTest(unittest.TestCase):
    def tearDown(self):
        self.assertNotIn("mlx.core", sys.modules)

    def test_invalid(self):
        for arm in (0, 16, "a", "", "C", True):
            with self.assertRaises((KeyError, ValueError)):
                observer.prepare(arm)
        with patch.dict(observer.PINS, {profile: "0" * 64}), self.assertRaises(ValueError):
            observer.prepare("A")
        with self.assertRaises(ValueError):
            observer.execute(None, {"scene": "kitchen"}, None, "A")

    def test_scoped_restoration(self):
        old = (profile.execute, subgroup.execute, baseline.observed)
        with patch.object(baseline, "execute", side_effect=RuntimeError), self.assertRaises(RuntimeError):
            observer.execute(None, {"scene": "room"}, None, "B")
        self.assertEqual(old, (profile.execute, subgroup.execute, baseline.observed))

    def simulate(self, arm, omit=False):
        loop, guarded, observed = observer.prepare(arm)
        self.assertIs(loop.__globals__, vars(profile))
        shape = ModuleType("test_shape")
        exec("def _backward(): pass", vars(shape))
        shape.backward_kernels = lambda: (object(), object(), object())
        training = SimpleNamespace(deterministic_shape=shape, deterministic_shape_keyfix=shape)
        job = dict(scene="room", tile_source_sha256="test", header_sha256="test")
        mx = SimpleNamespace(set_cache_limit=lambda value: value)
        modules = {"mlx_gs": SimpleNamespace(training=training), "mlx_gs.training": training}
        counter = []

        def drive(*_):
            for n, diagnostic in ((28, False), (7, True), (14, False), (7, True)):
                for _ in range(n):
                    profile.memory(mx)
                    shape.backward_kernels()[1](inputs=[None] * 4 + [SimpleNamespace(size=7)])
                    for _ in range(2 if diagnostic and not omit else 1):
                        for axis in ("horizontal", "vertical"):
                            baseline.fixed.kernel((5, 256, 384, 3), axis)()
                    profile.memory(mx)
            return dict(cases=[])

        def provision(stock):
            return stock[0], lambda **kw: [SimpleNamespace(shape=(7, 17))], stock[2]

        with ExitStack() as ctx:
            ctx.enter_context(patch.dict(sys.modules, modules))
            for module, name, value in (
                (profile, "memory", lambda _: counter.append(1)),
                (baseline.guard, "host_guard", lambda: {"position": len(counter)}),
                (subgroup.tiles, "candidate_kernels", provision),
                (baseline.fixed, "kernel", lambda *args: lambda: None),
                (subgroup, "binding", lambda scene: (job, job, {"cases": []}, {"cases": []})),
                (subgroup.compact, "execute", drive),
            ):
                ctx.enter_context(patch.object(module, name, value))
            with observed("room") as dispatch:
                result = guarded(mx, job, None)
        reads = [sample["allocator_read"] for sample in result["host_samples"]]
        self.assertEqual([sample["position"] for sample in result["host_samples"]], reads)
        return reads, dispatch, result["kernel_factory_calls"]

    def test_both_schedules(self):
        for arm, expected, early in (
            ("A", [0, 14, 28, 42, 54, 56, 69, 70, 84, 96, 98, 111], 6),
            ("B", [0, 14, 28, 40, 54, 56, 69, 70, 82, 96, 98, 111], 5),
        ):
            samples, proof, calls = self.simulate(arm)
            self.assertEqual(samples, expected)
            self.assertEqual(calls, 56)
            self.assertEqual(proof, dict(tile_calls=56, allocator_reads=112,
                                         filter_axes=["horizontal", "vertical"] * 70))
            self.assertLessEqual(max(b-a for a, b in zip(samples, samples[1:])), 14)
            for start in (32, 74):
                guards = [s-start for s in samples if start <= s < start+24]
                self.assertEqual(guards, [2*(early-1), 22])

    def test_only_guard_positions_differ(self):
        a, b = (observer.prepare(arm) for arm in ("A", "B"))
        for index in (0, 2):
            self.assertEqual(getattr(a[index], "__wrapped__", a[index]).__code__,
                             getattr(b[index], "__wrapped__", b[index]).__code__)
        self.assertNotEqual(a[1].__code__, b[1].__code__)

    def test_missing_detached_forward(self):
        for arm in ("A", "B"):
            with self.assertRaisesRegex(ValueError, "Missing or unexpected"):
                self.simulate(arm, omit=True)


if __name__ == "__main__":
    unittest.main()
