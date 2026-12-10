"""CPU-only training-backend identity and codec interoperability contracts."""
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from mlx_gs.training import practical_checkpoint as codec
from mlx_gs.training.keyfix_identity import BACKEND, checkpoint_identity, require_identity


class KeyfixTrainingIdentityTest(unittest.TestCase):
    def test_backend_bound_checkpoint(self):
        descriptor_sha=sha256(b"synthetic descriptor").hexdigest()
        bound=checkpoint_identity(descriptor_sha)
        self.assertEqual(bound,f"{BACKEND}:{descriptor_sha}")
        require_identity(bound)
        arrays={k:np.zeros(shape,dtype=dtype) for k,(shape,dtype) in codec.layout(2).items()}
        arrays["ids"][:]=[0,1]
        arrays["parents"][:]=-1
        with TemporaryDirectory() as tmp:
            for tag,identity,wrong in (("v1",descriptor_sha,bound),("keyfix",bound,descriptor_sha)):
                ck=Path(tmp)/tag
                codec.save(ck,identity,1,dict(next_id=2),arrays)
                header,payload=codec.load(ck,identity)
                self.assertEqual(header["identity"],identity)
                self.assertEqual(len(payload),19)
                with self.assertRaises(ValueError):
                    codec.load(ck,wrong)

    def test_foreign_or_malformed_identity_rejected(self):
        digest="a"*64
        for value in (digest,None,"bounded-sh0-keyfix-v2:"+digest,
                      BACKEND+":"+digest.upper(),BACKEND+":"+digest+"\n",BACKEND+":"+digest[:-1]):
            with self.subTest(value=value),self.assertRaises(ValueError):
                require_identity(value)
        for invalid in (None,digest.upper(),digest+"\n",digest[:-1]):
            with self.subTest(value=invalid),self.assertRaises(ValueError):
                checkpoint_identity(invalid)


if __name__=="__main__":
    unittest.main()
