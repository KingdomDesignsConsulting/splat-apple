"""CPU-only regression checks. Never create an MLX session or acquire a GPU lease."""
from contextlib import redirect_stderr, redirect_stdout
from importlib import import_module
from io import StringIO
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
import warnings

import run_phase491_room as current

prior = current.prior


class ObserverTest(unittest.TestCase):
    def setUp(self):
        self.assertNotIn("mlx.core", sys.modules)
        self.assertEqual(current.digest(Path(prior.__file__)), current.CONTROL)

    def tearDown(self):
        self.assertNotIn("mlx.core", sys.modules)

    def test_legacy_warning(self):
        for block in (1, 2, 3):
            route = prior.ROUTES[block]
            module = sys.modules[route]
            with self.subTest(block=block), warnings.catch_warnings(record=True) as captured:
                warnings.simplefilter("always")
                with (patch.object(sys, "argv", [route, "--help"]), redirect_stdout(StringIO()),
                      self.assertRaises(SystemExit) as status):
                    prior.runpy.run_module(route, run_name="__main__", alter_sys=True)
                self.assertEqual(status.exception.code, 0)
                self.assertEqual(len(captured), 1)
                self.assertIs(captured[0].category, RuntimeWarning)
                self.assertIn(repr(route) + " found in sys.modules", str(captured[0].message))
                self.assertIs(sys.modules[route], module)

    def test_clean_help_and_usage_errors(self):
        for block in (1, 2, 3):
            route = prior.ROUTES[block]
            module = sys.modules[route]
            for args, expected in [(["--help"], 0), (["--invalid-phase491-option"], 2)]:
                out, err = StringIO(), StringIO()
                with self.subTest(block=block, args=args), warnings.catch_warnings():
                    warnings.simplefilter("error", RuntimeWarning)
                    with (patch.object(module, "main", wraps=module.main) as called,
                          redirect_stdout(out), redirect_stderr(err), self.assertRaises(SystemExit) as status):
                        current.invoke(block, args)
                    self.assertEqual(status.exception.code, expected)
                    self.assertIn("usage:", (out if expected == 0 else err).getvalue())
                    self.assertNotIn("RuntimeWarning", err.getvalue())
                    self.assertIs(sys.modules[route], module)
                    called.assert_called_once_with(args)

    def test_reference_argv_and_restoration(self):
        route = current.ROUTES[0]
        args = ["trace.json", "--", "--descriptor", "example"]
        before = sys.argv
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            entry = import_module(route)
            with patch.object(entry, "main", side_effect=lambda: self.assertEqual(sys.argv, [route, *args])) as call:
                self.assertEqual(current.invoke(0, args), 0)
                call.assert_called_once_with()
            self.assertIs(sys.argv, before)
            with patch.object(entry, "main", side_effect=RuntimeError("observer failure")):
                with self.assertRaisesRegex(RuntimeError, "observer failure"):
                    current.invoke(0, args)
            self.assertIs(sys.argv, before)

    def test_status_and_errors(self):
        for block in (1, 2, 3):
            entry = sys.modules[current.ROUTES[block]]
            with patch.object(entry, "main", return_value=1):
                self.assertEqual(current.invoke(block, []), 1)
            with patch.object(entry, "main", side_effect=RuntimeError("child failure")):
                with self.assertRaisesRegex(RuntimeError, "child failure"):
                    current.invoke(block, [])
        for block in (-1, 4, True):
            with self.assertRaisesRegex(ValueError, "Unexpected observer route"):
                current.invoke(block, [])

    def test_controller_routing_and_cleanup(self):
        before = (prior.STAGE, prior.MODULE, prior.SOURCES, prior.observe, prior.guarded_child)
        def controller():
            self.assertEqual((prior.STAGE, prior.MODULE, prior.observe),
                             ("491", current.MODULE, current.observe))
            self.assertEqual(set(prior.sources()), set(current.SOURCES))
            return prior.room.campaign(None, prior.STAGE, Path(prior.__file__).name,
                                       prior.jobs, prior.summarize, prior.SOURCES)
        with patch.object(prior, "main", controller), patch.object(prior.room, "campaign", return_value=0) as run:
            self.assertEqual(current.main(), 0)
            run.assert_called_once_with(None, "491", "run_phase491_room.py", prior.jobs,
                                        prior.summarize, current.SOURCES)
        self.assertEqual((prior.STAGE, prior.MODULE, prior.SOURCES, prior.observe, prior.guarded_child), before)


if __name__ == "__main__":
    unittest.main(verbosity=2)
