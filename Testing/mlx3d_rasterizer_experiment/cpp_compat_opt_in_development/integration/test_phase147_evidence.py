import copy
import unittest
from phase147_evidence import indexed, parity, verify_interval

class Evidence(unittest.TestCase):
    def setUp(self):
        self.job = dict(kind="render",workload="small",density="moderate",block=0,mode="auto",seed=3)
        self.report = dict(job=self.job,status="PASS",output_checksums={"frame":"a"*64},
                           frames=[dict(label="frame",rgb="a"*64)])

    def test_typed_identity(self):
        contract = dict(self.job,kind="contracts")
        self.assertEqual(len(indexed([{"result":self.report},{"result":dict(self.report,job=contract)}],
                                      [self.job,contract])),2)

    def test_duplicate_missing(self):
        for rows in ([],[{"result":self.report}]*2):
            with self.assertRaises(ValueError):
                indexed(rows,[self.job])

    def test_corrupt_and_wrong_label(self):
        for mutation in (dict(label="other",rgb="a"*64),dict(label="frame",rgb="b"*64)):
            report=copy.deepcopy(self.report)
            report["frames"]=[mutation]
            with self.assertRaises(ValueError):
                indexed([{"result":report}],[self.job])

    def test_parity_fail_closed(self):
        for b in ({"frame":"b"*64},{"other":"a"*64}):
            with self.assertRaises(ValueError):
                parity(self.report["output_checksums"],b,["frame"])

    def test_timestamp_rejects_short_and_naive(self):
        for last in ("2026-12-02T18:00:01+00:00","2026-12-02T18:00:05"):
            with self.assertRaises(ValueError):
                verify_interval([{"utc":"2026-12-02T18:00:00+00:00"},{"utc":last}])
        verify_interval([{"utc":"2026-12-02T18:00:00+00:00"},{"utc":"2026-12-02T18:00:02+00:00"}])

if __name__=="__main__":
    unittest.main()
