"""CPU-only regression checks for the six predeclared camera schedules."""
from collections import Counter
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from run_phase296_camera_order import jobs, schedule, schedule_digest, SORTED, SHUFFLED


class CameraOrderTests(unittest.TestCase):
    def test_paired_order(self):
        rows = jobs("296")
        self.assertEqual([r["mode"] for r in rows],[SORTED,SHUFFLED,SHUFFLED,SORTED,SORTED,SHUFFLED])
        self.assertEqual([r["seed"] for r in rows],[20402,20402,20403,20403,20404,20404])
        for a,b in zip(rows[::2],rows[1::2]):
            self.assertEqual({k:v for k,v in a.items() if k not in ("position","mode")},
                             {k:v for k,v in b.items() if k not in ("position","mode")})

    def test_exposure(self):
        expected = {
            20402:"f1d49feef5e46786fa9f67fc7665628eac4fb29d5be3a69a0c9bcd5e0758e5d1",
            20403:"b7ec3dd91c10e0d8a20538c5c7b18eb19ee58e17e1775206f7fac288a669b0e7",
            20404:"ce870fa14c97f972aa65919cdf41abc93645e008c257d4eba2208abfa136e04d",
        }
        for seed, sha in expected.items():
            indices = list(range(255))
            a = schedule(np,indices,SORTED,seed)
            b = schedule(np,indices,SHUFFLED,seed)
            self.assertEqual(a,indices)
            self.assertEqual(sorted(b),a)
            self.assertEqual(schedule_digest(b),sha)
            self.assertEqual(b[600%255],a[600%255])
            for n in (600,601):
                self.assertEqual(Counter((a*3)[:n]),Counter((b*3)[:n]))

    def test_reject_wrong_inputs(self):
        for indices,mode,seed in ((list(range(254)),SHUFFLED,20402),
                                  (list(range(255)),SHUFFLED,1),
                                  (list(reversed(range(255))),SORTED,20402),
                                  (list(range(255)),"unknown",20402)):
            with self.assertRaises(ValueError):
                schedule(np,indices,mode,seed)


if __name__ == "__main__":
    unittest.main()
