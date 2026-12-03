"""CPU-only policy and failure recovery tests without importing MLX."""
import importlib.util
from pathlib import Path
from types import ModuleType, SimpleNamespace
import sys
import unittest
from unittest.mock import patch

def load_candidate():
    name = "_test_m4_adapter"
    package = ModuleType(name)
    api = SimpleNamespace(PersistentCppCompatRenderer=object)
    package.mlx3d_cpp_compat = api
    path=Path(__file__).resolve().parents[4]/"mlx_gs/renderer/experimental_m4.py"
    spec=importlib.util.spec_from_file_location(name+".experimental_m4",path)
    module=importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules,{name:package}):
        spec.loader.exec_module(module)
    return module

m=load_candidate()

class Boundaries(unittest.TestCase):
    def test_all_policy_edges(self):
        for n in (0,1024,4095,4096,4097):
            for w in (639,640,641):
                for cap in (2**22-1,2**22,2**22+1):
                    self.assertEqual(m.should_reset(n,w,360,cap),
                                     0<n<=4096 and w<=640 and cap>=2**22)
        self.assertEqual([m.choose_sort(1920,1080,8160,n) for n in
                         (31999999,32000000,34000000,34000001)],["auto",m.SCATTER,m.SCATTER,"auto"])

    def fake(self, *, pending=True, enabled=True, sort="auto", duplicate="auto", tile_range="auto"):
        renderer=object.__new__(m.ExperimentalM4Renderer)
        renderer._pending=pending
        renderer._reset=enabled
        renderer.last_reserve_reset=None
        renderer._renderer=SimpleNamespace(_capacity=2**22,n=1024,tile_sort_impl=sort,
          duplicate_sort_mode=duplicate,tile_range_mode=tile_range,selection=[],last_frame_counts={"active":1})
        return renderer

    def test_error_restores_reserve_pending_and_counts(self):
        r=self.fake()
        frame=r._renderer
        def failing(*a,**k):
            self.assertEqual(frame._capacity,0)
            frame.last_frame_counts={"active":8}
            frame.selection.append(("auto",4,8))
            raise RuntimeError("injected")
        frame.render=failing
        with self.assertRaisesRegex(RuntimeError,"injected"):
            r._render_prepared(SimpleNamespace(width=640,height=360),None)
        self.assertEqual((frame._capacity,frame.last_frame_counts,frame.selection,r._pending),
                         (2**22,{"active":1},[],True))
        frame.render=lambda *a,**k:{"image":42}
        self.assertEqual(r._render_prepared(SimpleNamespace(width=640,height=360),None),42)
        self.assertTrue(r.last_reserve_reset["applied"])
        self.assertFalse(r._pending)

    def test_explicit_and_unattested_fallback(self):
        for flags in ({"sort":"radix4"},{"duplicate":"active"},{"tile_range":"binary"},
                      {"enabled":False},{"pending":False}):
            r=self.fake(**flags)
            r._renderer.render=lambda *a,**k:{"image":42}
            r._render_prepared(SimpleNamespace(width=640,height=360),None)
            self.assertFalse(r.last_reserve_reset["applied"])
            self.assertEqual(r._renderer._capacity,2**22)

if __name__=="__main__":
    unittest.main()
