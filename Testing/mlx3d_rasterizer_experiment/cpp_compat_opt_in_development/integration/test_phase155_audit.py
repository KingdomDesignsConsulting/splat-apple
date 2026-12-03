"""Release audit regressions for source, dependency, free memory and time."""
import unittest
from audit_phase155_integrated import validate_provenance

class Provenance(unittest.TestCase):
    def setUp(self):
        self.report={"invariants":{"adapter_sha256":"a"},"dependency_inventory_sha":"d"}
        self.manifest={"invariants":{"adapter_sha256":"a"}}
        self.record={"free_memory_pct":20,"gate":{"confirmations":[
            {"utc":"2026-12-02T17:00:00+00:00"},{"utc":"2026-12-02T17:00:02+00:00"}]}}

    def check(self):
        validate_provenance(self.report,self.manifest,self.record,"d")

    def test_reject_wrong_source(self):
        self.report["invariants"]["adapter_sha256"]="other"
        with self.assertRaisesRegex(ValueError,"source"):
            self.check()

    def test_reject_wrong_inventory(self):
        self.report["dependency_inventory_sha"]="other"
        with self.assertRaisesRegex(ValueError,"dependency"):
            self.check()

    def test_reject_low_or_noninteger_memory(self):
        for bad in (19,True,20.5):
            self.record["free_memory_pct"]=bad
            with self.assertRaisesRegex(ValueError,"memory"):
                self.check()

    def test_admission_edge(self):
        self.check()
        self.record["gate"]["confirmations"][1]["utc"]="2026-12-02T17:00:01+00:00"
        with self.assertRaisesRegex(ValueError,"two seconds"):
            self.check()

if __name__=="__main__":
    unittest.main()
