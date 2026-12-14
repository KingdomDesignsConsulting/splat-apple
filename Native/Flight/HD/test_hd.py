"""HD CPU-only launch option, pacing, sampling and provenance controls."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parent))
import runner
import hd
from test_pacing import sample


class HD(unittest.TestCase):
    def options(self,width,mode,rate=None,opt=False):
        runner.validate_options(argparse.Namespace(width=width,mode=mode,hz=rate,experimental_4k=opt))

    def test_resolution(self):
        for width in hd.BENCH:
            height=width*9//16
            self.options(width,"bench",opt=width==3840)
            self.assertEqual(width*4%256,0)
            n=width//80
            self.assertEqual((len(range(n//2,width,n)),len(range(n//2,height,n))),(80,45))
            if width in hd.DISPLAY:
                for hz in (36,72):
                    self.options(width,"pace",rate=hz)
        for args in [(3840,"pace",36,True),(3840,"bench",None,False),(1280,"bench",None,True),
                     (1920,"pace",60,False),(1920,"bench",36,False),(2400,"pace",36,False)]:
            with self.assertRaises(ValueError):
                self.options(*args)

    def telemetry(self,rows,hz):
        text="PACE room 1920 350000 321\n"+json.dumps(rows)+"\nPASS pace\n"
        return runner.telemetry(text,"room",1920,321,350000,hz)

    def test_frequency(self):
        for hz in (36,72):
            rows=sample(width=1920, rate=hz)
            for i,row in enumerate(rows):
                row.update(submitHz=hz,h0=i,h1=1,h2=0,h3=0)
                if hz==72:
                    row.update(callback=row["began"]+.012,presented=row["began"]+.011)
            rows[0]["presented"]=0
            d=self.telemetry(rows,hz)
            self.assertEqual(d["completed_motion"]["unique"],600)
            self.assertEqual(d["presented_motion"]["unique"],599)
            self.assertEqual(d["presented_motion"]["changed"],598)
            self.assertTrue(d["meets30"])
            self.assertEqual(d["meets60"],hz==72)
            with self.assertRaises(ValueError):
                self.telemetry(rows,108-hz)
            for row in rows:
                row["h0"]=0
            with self.assertRaises(ValueError):
                self.telemetry(rows,hz)

    def test_caps(self):
        src=hd.sources()
        self.assertEqual(sha256(src["Engine.swift"].encode()).hexdigest(),
                         "df78cbd5a7ca5538a9a1bc71527ccc632fdfaf45f5e94915c217460222476fcb")
        self.assertIn("static let budget = 48_000_000",src["Engine.swift"])
        self.assertIn("1...400_000",src["Engine.swift"])
        self.assertIn("width = 1920",src["Studio.swift"])
        self.assertIn('["1920","1280","640"]',src["Entry.swift"])
        self.assertIn("let approach = 0.5 * (1 - cos(t))",src["Bench.swift"])


if __name__=="__main__":
    unittest.main()
