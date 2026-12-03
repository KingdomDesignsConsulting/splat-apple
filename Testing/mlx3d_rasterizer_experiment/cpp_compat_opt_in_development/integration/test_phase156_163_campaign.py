"""CPU tests for trial order, custody of timing pairs, and the rank dtype hook."""
import ast
from collections import Counter
import hashlib
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

from run_phase156_157_isolated import MODES, TAGS, jobs, summarize
from run_phase158_rank_width import rank8_scope
from audit_phase163_campaign import rank8_snapshot


class MatrixTests(unittest.TestCase):
    def test_each_mode_fills_each_position(self):
        for phase,modes in MODES.items():
            observed=Counter((i%4,j["mode"]) for i,j in enumerate(jobs(phase)))
            self.assertEqual(observed,Counter((i,mode) for i in range(4) for mode in modes))

    def test_per_frame_deltas_and_frame_hashes(self):
        rows=[]
        for job in jobs("156"):
            candidate=job["mode"]=="integrated"
            data=[{"tag":tag,"wall_ms":i*2+(5 if candidate else 2),"rgb":"a"*64}
                  for i,tag in enumerate(TAGS)]
            rows.append({"result":dict(job=job,status="PASS",frames=data,
                         dispatch=[],output_checksums={t:"a"*64 for t in TAGS},
                         startup_ms={"construction":0},memory={})})
        summary=summarize(rows,"156")
        self.assertEqual([x["modes"]["integrated"]["warm_delta"] for x in summary],[3]*4)
        other = rows[-1]["result"]
        other["frames"][1]["rgb"] = other["output_checksums"][TAGS[1]] = "b"*64
        with self.assertRaisesRegex(ValueError,"RGB mismatch"):
            summarize(rows,"156")

    def test_rank_width_changes_only_rank_output(self):
        mx=SimpleNamespace(int32="int32",uint8="uint8")
        original=Mock()
        module=SimpleNamespace(_radix_rank_hist_kernel=original)
        counts=[]
        with rank8_scope(mx,module,counts):
            module._radix_rank_hist_kernel(output_shapes=[(257,),(16,2)],
                                           output_dtypes=["int32","int32"],threadgroup=(256,1,1))
            with self.assertRaisesRegex(ValueError,"kernel contract"):
                module._radix_rank_hist_kernel(output_shapes=[(257,),(16,2)],
                                               output_dtypes=["int32","int32"],threadgroup=(512,1,1))
        self.assertIs(module._radix_rank_hist_kernel,original)
        self.assertEqual(original.call_args.kwargs["output_dtypes"],["uint8","int32"])
        self.assertEqual(counts,[257])

    def test_rank8_snapshot_and_device_scope(self):
        self.assertEqual(len(rank8_snapshot()),64)
        path=Path(__file__).with_name("phase159_rank8_candidate.py")
        recipe=ast.parse(path.read_text())
        names={"eligible","_rank8_for_frame","derive"}
        definitions=[node for node in recipe.body if isinstance(node,ast.FunctionDef) and node.name in names]
        controls={"hashlib":hashlib,"BASE_SHA":"56a2b0351f05eede765098267e2f9e114f40916136bcdd71a5fd4bbb91e31710"}
        exec(compile(ast.Module(body=definitions,type_ignores=[]),str(path),"exec"),controls)
        with self.assertRaisesRegex(ValueError,"protected source"):
            controls["derive"](b"modified snapshot")
        probe=controls["_rank8_for_frame"]
        renderer=SimpleNamespace(enable_rank8=True,tile_sort_impl="auto",duplicate_sort_mode="auto",tile_range_mode="auto")
        self.assertTrue(probe(renderer,2560,1440,14400,53_000_000))
        for width,slots in ((2559,53_000_000),(2560,52_999_999),(2560,56_000_001),(1920,54_000_000)):
            self.assertFalse(probe(renderer,width,1440,14400,slots))
        renderer.tile_sort_impl="radix4"
        self.assertFalse(probe(renderer,2560,1440,14400,54_000_000))
        renderer.tile_sort_impl="auto"
        renderer.enable_rank8=False
        self.assertFalse(probe(renderer,2560,1440,14400,54_000_000))


if __name__ == "__main__":
    unittest.main()
