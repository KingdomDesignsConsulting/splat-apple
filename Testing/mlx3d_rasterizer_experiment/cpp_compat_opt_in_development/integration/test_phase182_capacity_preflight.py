"""CPU checks for first-use eligibility, native growth, and failure recovery."""
import ast
from pathlib import Path
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch


class Native:
    n=700000
    duplicate_sort_mode=tile_sort_impl=tile_range_mode="auto"

    def __init__(self):
        self._capacity=54_436_542
        self.shapes=[]
        self.fail=False

    def _use_adaptive_capacity(self, needed):
        return True

    def _composite(self,*args):
        self.shapes.append(self._capacity)
        if self.fail:
            raise RuntimeError("injected expansion error")
        return self._capacity


class SyntheticParent:
    def _render_prepared(self,camera,background):
        frame=self._renderer
        before=frame._capacity
        counts=SimpleNamespace(astype=lambda dtype:65_401_643)
        try:
            result=frame._composite(None,None,None,None,None,counts,None,None,None,2560,1440,160,90,14400)
        except RuntimeError:
            frame._capacity=before
            raise
        self._pending=False
        return result


def load_candidate():
    path=Path(__file__).with_name("phase182_capacity_preflight.py")
    if not path.exists():
        raise FileNotFoundError(path)
    tree=ast.parse(path.read_text())
    tree.body=[statement for statement in tree.body if not (
        isinstance(statement,ast.ImportFrom) and statement.module=="mlx_gs.renderer.experimental_m4")]
    namespace={"ExperimentalM4Renderer":SyntheticParent}
    exec(compile(tree,str(path),"exec"),namespace)
    return namespace


class Preflight(unittest.TestCase):
    def setUp(self):
        self.candidate=load_candidate()
        self.renderer=object.__new__(self.candidate["PreflightM4Renderer"])
        self.renderer._renderer=Native()
        self.renderer._pending=True
        self.renderer._preflight_enabled=True
        self.renderer.last_preflight=None
        self.readbacks=[]
        def reduce(count):
            self.readbacks.append(count)
            return SimpleNamespace(item=lambda:count)
        mlx=SimpleNamespace(core=SimpleNamespace(int64="int64",sum=reduce))
        mock=patch.dict(sys.modules,{"mlx":mlx,"mlx.core":mlx.core})
        mock.start()
        self.addCleanup(mock.stop)

    def test_matches_native_growth_and_range(self):
        grow=self.candidate["capacity_for"]
        self.assertEqual(grow(65_401_643,54_436_542,True),68_672_749)
        self.assertEqual(grow(100,70,False),1149)
        self.assertEqual(grow(9,9,True),9)
        for needed in (-1,2**31-1,2**31):
            with self.assertRaises(OverflowError):
                grow(needed,0,True)

    def test_first_eligible_render_only(self):
        view=SimpleNamespace(width=2560,height=1440)
        self.assertEqual(self.renderer._render_prepared(view,None),68_672_749)
        self.assertEqual(self.renderer.last_preflight["before"],54_436_542)
        self.assertEqual(self.renderer._render_prepared(view,None),68_672_749)
        self.assertIsNone(self.renderer.last_preflight)
        self.assertEqual(self.readbacks,[65_401_643])

    def test_fallback_and_error_cleanup(self):
        view=SimpleNamespace(width=1920,height=1080)
        self.assertEqual(self.renderer._render_prepared(view,None),54_436_542)
        self.assertEqual(self.readbacks,[])
        self.renderer._pending=True
        self.renderer._renderer.fail=True
        with self.assertRaisesRegex(RuntimeError,"injected"):
            self.renderer._render_prepared(SimpleNamespace(width=2560,height=1440),None)
        self.assertTrue(self.renderer._pending)
        self.assertEqual(self.renderer._renderer._capacity,54_436_542)
        self.assertNotIn("_composite",vars(self.renderer._renderer))
        self.assertIsNone(self.renderer.last_preflight)


if __name__=="__main__":
    unittest.main()
