"""Exercise the actual population session on the explicitly selected CPU device."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import mlx.core as mx
import numpy as np

mx.set_default_device(mx.cpu)

from mlx_gs.training import practical_checkpoint as checkpoint
from mlx_gs.training.practical_session import PopulationPolicy,PracticalSession


class TestPopulation(unittest.TestCase):
    def initialized(self):
        n=8
        params={name:mx.zeros((n,*shape),dtype=mx.float32)
                for name,shape in zip(checkpoint.FIELDS,checkpoint.SHAPES)}
        params["quaternions"]=mx.array([[1.,0.,0.,0.]]*n)
        params["scales"]=mx.full((n,3),-2.9,dtype=mx.float32)
        policy=PopulationPolicy(interval=2,growth=3,min_points=4,max_points=16)
        session=PracticalSession(params,"cpu-population",policy,[4,7,2],239)
        session.steps=3
        for name,rate in zip(checkpoint.FIELDS,checkpoint.RATES):
            m=mx.arange(params[name].size,dtype=mx.float32).reshape(params[name].shape)
            session.optimizers[name].state={"step":mx.array(3,dtype=mx.uint64),
                "learning_rate":mx.array(rate,dtype=mx.float32),name:{"m":m,"v":m*m}}
        session.score=mx.arange(n,dtype=mx.float32)
        session.observations=mx.ones((n,),dtype=mx.uint32)
        return session

    def test_exact_lineage_moments_and_rng_across_resume(self):
        previous=self.initialized()
        event=previous.apply_edit([1],[4],[2])
        self.assertEqual((event["before"],event["after"],previous.next_view()),(8,9,4))
        np.testing.assert_array_equal(previous.ids,[0,1,3,5,6,7,8,9,10])
        np.testing.assert_array_equal(previous.parents,[-1,-1,-1,-1,-1,-1,1,4,4])
        with TemporaryDirectory() as directory:
            path=Path(directory)/"checkpoint.splat"
            previous.save(path)
            restored=PracticalSession.load(path,previous.identity)
            self.assertEqual(previous.rng.bit_generator.state,restored.rng.bit_generator.state)
            self.assertEqual(previous.next_view(),restored.next_view())
            self.assertEqual(previous.apply_edit([1],[6],[0]),restored.apply_edit([1],[6],[0]))
            self.assertEqual(previous.rng.bit_generator.state,restored.rng.bit_generator.state)
            for name in previous.params:
                np.testing.assert_array_equal(np.asarray(previous.params[name]),np.asarray(restored.params[name]))
                for m in ("m","v"):
                    a,b=(np.asarray(s.optimizers[name].state[name][m]) for s in (previous,restored))
                    np.testing.assert_array_equal(a,b)
                    self.assertFalse(a[-3:].any())

    def test_late_validation_failure_leaves_checkpoint_identical(self):
        previous=self.initialized()
        def reject(*_):
            raise FloatingPointError("injected after staging")
        with TemporaryDirectory() as directory:
            before,after=(Path(directory)/name for name in ("before.splat","after.splat"))
            previous.save(before)
            with self.assertRaises(FloatingPointError):
                previous.apply_edit([1],[4],[2],validate=reject)
            previous.save(after)
            self.assertEqual(before.read_bytes(),after.read_bytes())


if __name__=="__main__":
    unittest.main()
