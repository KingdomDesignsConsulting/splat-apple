import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from mlx_gs.training import practical_checkpoint as codec


def state(n):
    arrays={name:np.zeros(shape,dtype=dtype) for name,(shape,dtype) in codec.layout(n).items()}
    arrays["ids"][:]=np.arange(n)
    arrays["parents"][:]=-1
    arrays["parameter_means"][:,0]=np.arange(n,dtype=np.float32)*.001
    return arrays


class TestPopulationCheckpoint(unittest.TestCase):
    def test_larger_roundtrip_and_atomic_no_overwrite(self):
        n=50_000
        arrays=state(n)
        runtime=dict(next_id=n,sampler_order=[3,9],rng=np.random.default_rng(231).bit_generator.state)
        with TemporaryDirectory() as folder:
            path=Path(folder)/"state.bin"
            codec.save(path,"fixture",100,runtime,arrays)
            file_digest=hashlib.sha256(path.read_bytes()).hexdigest()
            info,read=codec.load(path,"fixture")
            self.assertEqual(info["runtime"],runtime)
            self.assertEqual(info["steps"],100)
            for name in arrays:
                np.testing.assert_array_equal(read[name],arrays[name])
            with self.assertRaises(FileExistsError):
                codec.save(path,"fixture",101,runtime,arrays)
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(),file_digest)

    def test_identity_truncation_and_mutation(self):
        with TemporaryDirectory() as folder:
            path=Path(folder)/"state.bin"
            codec.save(path,"fixture",4,dict(next_id=4),state(4))
            with self.assertRaises(ValueError):
                codec.load(path,"other")
            good=path.read_bytes()
            for bad in (good[:-1],good+b"x",good[:48]+bytes([good[48]^1])+good[49:],
                        good[:-1]+bytes([good[-1]^1]),b"not a population checkpoint"):
                path.write_bytes(bad)
                with self.assertRaises(ValueError):
                    codec.load(path,"fixture")

    def test_tensor_and_population_contract(self):
        with TemporaryDirectory() as folder:
            path=Path(folder)/"state.bin"
            for name,value in (("parents",1),("ids",-1),("score",-1),("v_means",-1),
                               ("parameter_means",float("nan"))):
                arrays=state(4)
                arrays[name][0]=value
                with self.assertRaises(ValueError):
                    codec.save(path,"fixture",4,dict(next_id=4),arrays)
                self.assertFalse(path.exists())
            with self.assertRaises(ValueError):
                codec.metadata("fixture",4,100_001,{})


if __name__=="__main__":
    unittest.main()
