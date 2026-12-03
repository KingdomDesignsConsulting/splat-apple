"""CPU checks for limit enforcement, asset identity, and conservative bounds."""
import json
import unittest

import numpy as np
from phase147_evidence import identity
from phase177_geometry_prototypes import bound_probe, compare_images, lod_indices, near_plane_source
from qualification_common import digest
from run_phase175_180_architecture import REPLAY, jobs
from workload_budgets import INDEX_LIMIT, WorkloadBudget, WorkloadLimitError, logical_bytes


class Architecture(unittest.TestCase):
    def test_limits_fall_closed_and_inclusive(self):
        for invalid in (True,-1,0,1.1):
            with self.assertRaises(ValueError):
                WorkloadBudget(max_pixels=invalid)
        guard=WorkloadBudget(max_sorted_slots=256,max_duplicates=255)
        guard.check_sort(256,2)
        guard.check_duplicates(255)
        for action in (lambda:guard.check_sort(257,2),lambda:guard.check_duplicates(256),
                       lambda:WorkloadBudget().check_sort(INDEX_LIMIT+1,2)):
            with self.assertRaises(WorkloadLimitError):
                action()
        self.assertEqual(logical_bytes(257,2)["ordinary_histogram"],128)

    def test_replay_identity(self):
        matrix=jobs("180")
        self.assertEqual(len({identity(j) for j in matrix}),13)
        self.assertTrue(all(j["replay"]==digest(REPLAY) for j in matrix if j["kind"]=="replay"))
        scenarios=json.loads(REPLAY.read_text())["scenarios"].values()
        self.assertTrue(all(s["events"][0]["camera"]==s["events"][1]["camera"] for s in scenarios))

    def test_near_plane_derivation_requires_single_anchor(self):
        anchor="    const float z_safe = (z > znear ? z : 1.0f);"
        self.assertIn("depths[g] = z;",near_plane_source(anchor))
        for bad in ("",anchor+anchor):
            with self.assertRaises(ValueError):
                near_plane_source(bad)

    def test_hierarchy_cannot_discard_near_plane_ties(self):
        data=np.array([[0,0,-1]]*1024+[[0,0,0],[0,0,.01],[0,0,2]],dtype=np.float32)
        record,ids=bound_probe(np,data,np.eye(4),.01)
        self.assertTrue(record["rejected"]>0)
        self.assertTrue(np.all(data[ids,2]<.01))

    def test_quality_identity_and_stable_indices(self):
        image=np.zeros((8,8,3),dtype=np.float32)
        values,_=compare_images(np,image,image)
        self.assertEqual(values["ssim"],1.)
        self.assertIsNone(values["psnr"])
        xyz=np.ones((10,3))
        selected=lod_indices(np,xyz,np.zeros(10),np.zeros(10),np.eye(4),.5)
        self.assertEqual(selected.tolist(),list(range(5)))


if __name__=="__main__":
    unittest.main()
