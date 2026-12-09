"""Count the geometry signature in all six retained Phase 296 endpoints on camera 601."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[4]/"mlx_gs/training"))
import practical_checkpoint as ck
from gradient_reference import project


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def inspect(originals, bundle):
    audit=json.loads((HERE/"phase296_physical_audit.json").read_text())
    source=bundle/"initial_state.npz"
    assert sha(source)=="2f8a7b911417d326162b948cc2cbeaa97df6ea4077d00793c7983a100e5f7ebd"
    with np.load(source,allow_pickle=False) as data:
        pose=data["W2C"][90].astype(float)
        intr=data["intrinsics"][90].astype(float)
    for seed in (20402,20403,20404):
        sibling=bundle.parent / f"p295-center-{seed}"
        receipt=json.loads((sibling/"receipt.json").read_text())
        state=sibling/"initial_state.npz"
        assert receipt["initial_state_sha256"]==sha(state) and receipt["camera_order"][90]=="DSCF5668.JPG"
        with np.load(state,allow_pickle=False) as data:
            assert np.array_equal(data["W2C"][90],pose) and np.array_equal(data["intrinsics"][90],intr)
    workers=[]
    for row in audit["workers"]:
        checkpoint=originals/(row["worker"]+".private.splat")
        endpoint=originals/(row["worker"]+".endpoint.json")
        assert sha(checkpoint)==row["checkpoint_sha256"] and sha(endpoint)==row["endpoint_sha256"]
        details=json.loads(endpoint.read_text())
        meta,arrays=ck.load(checkpoint,details["identity"])
        sampler=details["sampler"]
        assert sampler["step601_view"]=="DSCF5668.JPG" and sampler["indices"][600%255]==90
        assert meta["runtime"]["sampler_order"]==sampler["indices"]
        values=[arrays["parameter_"+k].astype(float) for k in ck.FIELDS]
        xy,conics,_,_=project(values,pose,intr)
        eig=np.linalg.eigvalsh(conics)
        cond=eig[:,1]/eig[:,0]
        radius=np.minimum(np.ceil(3/np.sqrt(eig[:,0])),1000)
        depth=values[0]@pose[2,:3]+pose[2,3]
        front=depth>.01
        # Pixel positions are integers. Evaluate whether the raw tile interval
        # misses every actual column/row before the implementation clips endpoints.
        tile_min=np.floor((xy-radius[:,None])/16)
        tile_max=np.floor((xy+radius[:,None])/16)
        offscreen=np.any((tile_min>=[16,12]) | (tile_max<[0,0]),axis=1)
        signature=front & offscreen & (radius==1000) & (cond>=1e5)
        newborn=arrays["ids"]>=details["events"][-2]["next_id"]
        workers.append(dict(worker=row["worker"],original_recovery_pass=row["passed"],
                            population=len(signature),front=int(front.sum()),
                            new_children=int(newborn.sum()),signature_rows=int(signature.sum()),
                            signature_children=int(np.sum(signature&newborn)),
                            observed_failing_row_matches=(bool(signature[4084]) if not row["passed"] else None)))
    return dict(camera="DSCF5668.JPG",scope="One matched continuation camera across six distinct retained states; labels are per worker. Individual rows are not independent trials.",
                diagnostic_definition="Positive z > 0.01, largest projected 3-sigma radius clipped to 1000, unclipped tile bounds wholly offscreen, float64 projected covariance condition >= 100000. Selected after observing the original failure. Does not imply pixel contribution or causation.",
                workers=workers,totals={k:sum(w[k] for w in workers) for k in ("population","front","new_children","signature_rows","signature_children")})


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("originals",type=Path)
    parser.add_argument("bundle",type=Path)
    args=parser.parse_args()
    print(json.dumps(inspect(args.originals,args.bundle),indent=2,allow_nan=False))
