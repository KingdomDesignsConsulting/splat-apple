import unittest

import numpy as np

from mlx_gs.training.population_remap import plan,remap


class Population(unittest.TestCase):
    def test_stable_survivors_with_fresh_child_identity(self):
        edit=plan(np.array([5,9,15],dtype=np.int64),[False,True,False],
                  np.array([2],dtype=np.int64),18,4)
        np.testing.assert_array_equal(edit.ids,[5,15,18])
        p={"x":np.array([[1,3],[2,4],[5,7]],dtype=np.float32)}
        states={"x":{"m":p["x"]*2,"v":p["x"]*4}}
        updated,m=remap(np,p,states,edit)
        np.testing.assert_array_equal(updated["x"],[[1,3],[5,7],[5,7]])
        np.testing.assert_array_equal(m["x"]["m"],[[2,6],[10,14],[0,0]])
        np.testing.assert_array_equal(m["x"]["v"],[[4,12],[20,28],[0,0]])
        self.assertEqual(edit.next_id,19)

    def test_invalid_capacity_and_parent_leave_inputs(self):
        ids=np.array([7,11],dtype=np.int64)
        for budget,prune,parents in ((2,[False,False],[1]),(3,[True,False],[0]),(3,[True,True],[])):
            with self.assertRaises(ValueError):
                plan(ids,prune,np.array(parents,dtype=np.int64),13,budget)
        np.testing.assert_array_equal(ids,[7,11])

    def test_noop_preserves_order(self):
        edit=plan(np.array([4,1],dtype=np.int64),[False,False],np.array([],dtype=np.int64),5,2)
        np.testing.assert_array_equal(edit.ids,[4,1])
        self.assertEqual(edit.next_id,5)


if __name__=="__main__":
    unittest.main()
