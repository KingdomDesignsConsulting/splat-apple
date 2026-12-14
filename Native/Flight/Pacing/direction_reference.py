"""Independent CPU oracle for the fixed nine-row directional fixture."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
import reference


def expected():
    rows = reference.fixture().astype(float)
    # Independent matrix-vector formulation in Float64. Flattened DC,x,y,z rows.
    xyz = rows[:,:3]
    rays = -xyz / np.linalg.norm(xyz,axis=1,keepdims=True)
    coeff = np.tile([[.12,.14,-.09],[.11,-.21,.13],[-.05,.14,-.12]],(len(rows),1,1))
    delta = np.arange(1,10)[:,None]*[.02,-.01,.01]+np.einsum("ij,ijk->ik",rays,coeff)
    if np.max(delta) <= .16 or np.min(delta) >= -.16:
        raise ValueError("Both saturation cases required")
    original = reference.render(rows)[0]
    rows[:,4:7] = np.clip(rows[:,4:7]+np.clip(delta,-.16,.16),0,1)
    img,order = reference.render(rows)
    if order != [1,0,2,3,4,8] or np.array_equal(original,img):
        raise ValueError("Inactive correction or changed visibility")
    return img


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--receipt",type=Path)
    p.add_argument("--pin")
    p.add_argument("--out",type=Path,required=True)
    a = p.parse_args()
    os.umask(0o077)
    expected_frame = expected()
    result = dict(status="PASS", native=bool(a.receipt), expected=sha256(reference.bgra(expected_frame)).hexdigest(),
                  source=sha256(Path(__file__).read_bytes()).hexdigest())
    if a.receipt:
        raw = a.receipt.read_bytes()
        if sha256(raw).hexdigest()!=a.pin:
            raise ValueError("Wrong receipt")
        r = json.loads(raw)
        if r["status"]!="PASS" or r["cpu"] or r["lock_events"][-1]["event"]!="owner_closed" or not r["inventory"]["direction"]:
            raise ValueError("Not a closed direction run")
        img = reference.decode(a.receipt.parent/"synthetic.bgra",r["outputs"]["hashes"]["synthetic.bgra"],(64,36))
        err = np.abs(img.astype(float)-expected_frame)
        result.update(receipt=a.pin, max_error=float(err.max()), mae=float(err.mean()))
        if err.max()>2 or err.mean()>.25:
            result["status"]="FAIL"
    with a.out.open("x") as f:
        json.dump(result,f,sort_keys=True,indent=2)
    print(result)
    raise SystemExit(result["status"]!="PASS")
