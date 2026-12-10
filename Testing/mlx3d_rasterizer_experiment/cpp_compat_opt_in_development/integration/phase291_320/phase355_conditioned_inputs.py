"""Authenticate and independently project the Phase 349 conditioned witness."""
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[3]
sys.path[:0] = [str(HERE), str(ROOT)]

import audit_phase349_timing_inputs as frozen
from mlx_gs.training import gradient_reference
from mlx_gs.training.practical_checkpoint import FIELDS

VIEW = 243
ROW = 4056
ID = 5051
PARENT = 4729
TILE = 191
CASE_DIGEST = "574a6a07fc794a891a80037c3197f39f4c9e5615ccc221dd0ef3578304a23a7e"
CASE_FILE = HERE / "phase291_320/phase349_kitchen_timing_failure_readback.json"


def fixture():
    raw = CASE_FILE.read_bytes()
    if sha256(raw).hexdigest() != CASE_DIGEST:
        raise ValueError("Phase 349 diagnostic evidence differs")
    case = json.loads(raw)
    spec, saved, arrays, train, poses, intrinsics = frozen.state_fixture()
    if (spec["checkpoint_sha256"] != case["checkpoint_sha256"] or
            int(arrays["ids"][ROW]) != ID or int(arrays["parents"][ROW]) != PARENT or
            train[VIEW]["role"] != "train"):
        raise ValueError("Conditioned row, train role or source checkpoint differs")
    return spec, saved, arrays, train[VIEW], poses[VIEW], intrinsics[VIEW]


def cpu_projection(params, pose, intrinsics, row=ROW):
    values = [np.asarray(params[name][row:row+1], dtype=np.float64) for name in FIELDS]
    pose = np.asarray(pose, dtype=np.float64)
    intrinsic = np.asarray(intrinsics, dtype=np.float64)
    means, conics, _, _ = gradient_reference.project(values, pose, intrinsic)
    covariance = np.linalg.inv(conics[0])
    values = np.linalg.eigvalsh(covariance)
    depth = (pose @ np.append(params["means"][row].astype(float), 1.))[2]
    radius = min(1000, int(np.ceil(3*np.sqrt(values[1]))))
    top, bottom = (np.clip(np.floor((means[0] + s*radius)/16), (0, 0), (15, 11)) for s in (-1, 1))
    return dict(depth=float(depth), center=means[0].tolist(), covariance_determinant=float(np.linalg.det(covariance)),
                covariance_condition_number=float(values[1]/values[0]), eigenvalues=values.tolist(),
                radius=radius, tile_bounds=[top.astype(int).tolist(), bottom.astype(int).tolist()])


if __name__ == "__main__":
    spec, _, arrays, _, pose, intrinsics = fixture()
    params = {name: arrays["parameter_"+name] for name in FIELDS}
    geometry = cpu_projection(params, pose, intrinsics)
    print(json.dumps(dict(checkpoint_sha256=spec["checkpoint_sha256"], view_index=VIEW,
                          row=ROW, stable_id=ID, parent_id=PARENT, **geometry), indent=2))
