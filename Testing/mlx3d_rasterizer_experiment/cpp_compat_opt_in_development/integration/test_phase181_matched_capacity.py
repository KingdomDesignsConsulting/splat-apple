"""CPU-only admission and matched-capacity regression checks."""
import unittest
from unittest.mock import patch

from phase147_evidence import identity
import run_phase181_matched_capacity as runner


class Admission(unittest.TestCase):
    def test_requires_consecutive_readings_within_35(self):
        lines=[(0,f'"Device Utilization %" = {n}',"") for n in (30,36,35,34)]
        ticks=[f"2026-12-03T19:00:{s}+00:00" for s in ("00","03","14","17")]
        report={"gpu_gate_attempts":[]}
        with patch.object(runner,"command",side_effect=lines),patch.object(runner,"utc_now",side_effect=ticks):
            with patch.object(runner.time,"sleep"):
                gate=runner.stable_gate(report,settle_seconds=4)
        self.assertEqual([r["utilization_pct"] for r in gate["confirmations"]],[35,34])
        self.assertEqual(gate["ceiling"],35)

    def test_missing_sensor_never_admits(self):
        report={"gpu_gate_attempts":[]}
        with patch.object(runner,"command",return_value=(0,"","")),patch.object(runner.time,"sleep"):
            with self.assertRaisesRegex(RuntimeError,"two consecutive"):
                runner.stable_gate(report,settle_seconds=0)

    def test_all_cells_and_shared_capacity(self):
        jobs=runner.jobs("181")
        self.assertEqual(len({identity(job) for job in jobs}),32)
        for block in range(4):
            rows=[job for job in jobs if block==job["block"]]
            self.assertEqual(len(rows),8)
            self.assertEqual(len({(j["prior"],j["active"],j["target"]) for j in rows}),1)
            self.assertEqual({j["gpu_ceiling"] for j in rows},{35})


if __name__=="__main__":
    unittest.main()
