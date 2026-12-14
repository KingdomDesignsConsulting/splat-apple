"""Synthetic CPU dispatch checks. No native imports or retained targets."""
from contextlib import ExitStack
from types import ModuleType, SimpleNamespace
import sys
import unittest
from unittest.mock import patch

from phase291_320 import phase494_observer as observer

baseline, subgroup, profile = observer.baseline, observer.subgroup, observer.profile


class ObserverTest(unittest.TestCase):
    def tearDown(self):
        self.assertNotIn("mlx.core", sys.modules)

    def test_invalid(self):
        for warm in (0, 1, 2.0, 15, 17, True):
            with self.assertRaises(ValueError):
                observer.prepare(warm)
        with patch.dict(observer.PINS, {profile: "0" * 64}), self.assertRaises(ValueError):
            observer.prepare(2)
        with self.assertRaises(ValueError):
            observer.execute(None, {"scene": "kitchen"}, None, 2)

    def test_scoped_restoration(self):
        old = (profile.execute, subgroup.execute, baseline.observed)
        with patch.object(baseline, "execute", side_effect=RuntimeError), self.assertRaises(RuntimeError):
            observer.execute(None, {"scene": "room"}, None, 16)
        self.assertEqual(old, (profile.execute, subgroup.execute, baseline.observed))

    def simulate(self, warm, omit=False):
        loop, guarded, observed = observer.prepare(warm)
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
            for n, diagnostic in ((warm + 12, False), (7, True), (14, False), (7, True)):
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
        for warm, count, pairs, readings in (
            (2, 42, 56, [0, 14, 28, 41, 42, 56, 70, 83]),
            (16, 56, 70, [0, 14, 28, 42, 56, 69, 70, 84, 98, 111]),
        ):
            samples, proof, calls = self.simulate(warm)
            self.assertEqual(samples, readings)
            self.assertEqual(proof, dict(tile_calls=count, allocator_reads=2*count,
                                         filter_axes=["horizontal", "vertical"] * pairs))
            self.assertEqual(calls, count)
            self.assertEqual([s//2 - warm + 1 for s in samples if warm*2 <= s < (warm+12)*2], [6])

    def test_missing_detached_forward(self):
        for warm in (2, 16):
            with self.assertRaisesRegex(ValueError, "Missing or unexpected"):
                self.simulate(warm, omit=True)


if __name__ == "__main__":
    unittest.main()
