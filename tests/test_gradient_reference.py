"""CPU-only independent reference checks."""
import unittest

import numpy as np
from mlx_gs.training.gradient_reference import difference, project, render


class Reference(unittest.TestCase):
    def test_one_pixel_closed_form(self):
        v=[np.zeros((1,2)),np.eye(2)[None],np.array([[.47]]),
           np.array([[.2,.7,.4]]),np.array([.1,.3,.2])]
        u=np.array([.4,-.8,.7])
        def objective(args):
            return render(args,[0],[0,1],1,1,1)[0,0]@u
        survive=np.exp(-.47)
        derivatives=difference(objective,v)
        np.testing.assert_allclose(derivatives[2],[[survive*((v[3][0]-v[4])@u)]],atol=1e-9)
        np.testing.assert_allclose(derivatives[3],[u*(1-survive)],atol=1e-9)
        np.testing.assert_allclose(derivatives[4],u*survive,atol=1e-9)
        np.testing.assert_array_equal(derivatives[0],0)

    def test_long_overlap_and_termination(self):
        for n,opacity,expected in ((330,.017,330),(50,.9,10)):
            v=[np.zeros((n,2)),np.tile(np.eye(2),(n,1,1)),np.full((n,1),opacity),
               np.ones((n,3)),np.zeros(3)]
            rgb=render(v,list(range(n)),[0,n],1,1,1)[0,0]
            np.testing.assert_allclose(rgb,-np.expm1(-expected*opacity),atol=1e-12)

    def test_covariance_and_quaternion_sign(self):
        v=[np.array([[.1,-.3,3.]]),np.array([[-1.,-1.4,-2.]]),np.array([[.7,.3,.2,.1]]),
           np.zeros((1,1)),np.zeros((1,1,3))]
        pose=np.eye(4)
        a=project(v,pose,(11,9,6,6))
        v[2] *= -1
        b=project(v,pose,(11,9,6,6))
        for lhs,rhs in zip(a,b):
            np.testing.assert_array_equal(lhs,rhs)
        self.assertGreater(np.linalg.eigvalsh(a[1][0]).min(),0)


if __name__=="__main__":
    unittest.main()
