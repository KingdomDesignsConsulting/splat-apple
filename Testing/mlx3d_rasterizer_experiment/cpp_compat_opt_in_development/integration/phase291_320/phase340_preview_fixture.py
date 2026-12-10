"""Two world-space SH0 checkpoints for the versioned preview depth-key boundary."""

from hashlib import sha256
import json

import numpy as np

from mlx_gs.training import practical_checkpoint as codec
from mlx_gs.training.gradient_reference import project, render


def make_fixture(root, *, spill):
    """Return one synthetic checkpoint and the two authenticated preview requests."""
    root.mkdir(parents=True, exist_ok=True)
    depth = 40.0 if spill else 8.0
    arrays = {name: np.zeros(shape, dtype=dtype) for name, (shape, dtype) in codec.layout(2).items()}
    arrays["ids"][:] = [0, 1]
    arrays["parents"][:] = -1
    # With f=16 and a zero principal point the near center is (24,8) and the far
    # center is (8,8). Both 2-pixel radii lie strictly inside their assigned tile.
    arrays["parameter_means"][:] = [[1.5, .5, 1], [.5*depth, .5*depth, depth]]
    arrays["parameter_scales"][:] = -8
    arrays["parameter_quaternions"][:, 0] = 1
    arrays["parameter_sh_coeffs"][:, 0] = [[2, -2, -2], [-2, 2, -2]]
    fixture = "spill" if spill else "ordinary"
    identity = sha256(f"phase340/preview/{fixture}".encode()).hexdigest()
    checkpoint = root / f"{fixture}.splat"
    codec.save(checkpoint, identity, 1, {"next_id": 2}, arrays)
    camera = dict(id="synthetic", role="train", size=[32, 16], intrinsics=[16, 16, 0, 0],
                  w2c=np.eye(4).tolist())
    prepared = sha256(b"".join(arrays["parameter_"+f].tobytes() for f in codec.FIELDS)).hexdigest()
    body = dict(checkpoint_sha256=sha256(checkpoint.read_bytes()).hexdigest(), identity=identity,
                camera=camera, provenance=dict(protocol_sha256=identity, prepared_sha256=prepared))
    descriptors = {}
    for version, renderer in ((1, "bounded-sh0-v1"), (2, "bounded-sh0-keyfix-v2")):
        descriptor = root / f"{fixture}-v{version}.json"
        payload = (json.dumps(dict(**body, version=version, renderer=renderer), sort_keys=True) + "\n").encode()
        with descriptor.open("xb") as stream:
            stream.write(payload)
        descriptors[version] = (descriptor, sha256(payload).hexdigest())
    return checkpoint, descriptors


def expected_frame(params, camera):
    """Independently render the fixed tile layout in float64 from world parameters."""
    values = tuple(params[field].astype(np.float64) for field in codec.FIELDS)
    xy, conics, opacity, colors = project(values, np.asarray(camera["w2c"]), camera["intrinsics"])
    np.testing.assert_allclose(xy, [[24, 8], [8, 8]], atol=0, rtol=0)
    cov = np.linalg.inv(conics)
    radii = np.ceil(3*np.sqrt(np.linalg.eigvalsh(cov)[:, -1]))
    np.testing.assert_array_equal(radii, [2, 2])
    return render((xy, conics, opacity, colors, np.zeros(3)), np.array([1, 0]), np.array([0, 1, 2]),
                  height=16, width=32, tile=16)
