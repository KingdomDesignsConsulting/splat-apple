"""CPU checks for Morton bit layout, conservative boundaries, and compaction orchestration."""
import unittest

import numpy as np

from phase187_spatial_clusters import Clusters, nodes_visible, spread
from phase188_visibility_compaction import compact


class Geometry(unittest.TestCase):
    def test_morton_bit_placement(self):
        values = np.arange(1024,dtype=np.uint32)
        result = spread(values)
        expected = sum(((values >> i) & 1) << (3*i) for i in range(10))
        np.testing.assert_array_equal(result,expected)

    def test_plane_boundary_is_conservative(self):
        points = np.array([[0,0,-4],[0,0,.01],[100,0,-.09],[3,2,4]],dtype=np.float32)
        clusters = Clusters(points,points,np.arange(len(points)),len(points))
        poses = (
            np.array([0,0,1,0],dtype=np.float32),
            np.array([.001,0,1,0],dtype=np.float32),
        )
        for pose in poses:
            seen = nodes_visible(np,clusters,pose,.01)
            self.assertFalse(seen[0])
            self.assertTrue(seen[1])
            self.assertTrue(seen[-1])
            exact = points.astype(np.float64) @ pose[:3].astype(np.float64) + float(pose[3])
            self.assertFalse(np.any(~seen & (exact>=.01)))

    def test_stable_prefix_and_bypasses(self):
        def scatter(*,inputs,output_shapes,output_dtypes,grid,threadgroup):
            visible,prefix,_ = inputs
            selected = np.zeros(output_shapes[0],dtype=output_dtypes[0])
            original = np.flatnonzero(visible)
            selected[prefix[original]-1] = original
            return selected,
        for mask in ([],[False],[True],[True,False,False,True,False,True],
                     [False]*258,[True]*258):
            raw = np.array(mask,dtype=np.bool_)
            indices, kept = compact(np,scatter,raw)
            actual = np.arange(len(mask)) if indices is None else indices
            np.testing.assert_array_equal(actual,np.flatnonzero(mask))
            self.assertEqual(kept,sum(mask))


if __name__=="__main__":
    unittest.main()
