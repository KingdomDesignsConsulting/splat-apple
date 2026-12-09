"""Independent Decimal check of the row-only Metal probe at its native pixel weights."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

from audit_phase298_independent import decimal_gradient
from phase298_pixel_shape_vjp import pixel_weights

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[4]/"mlx_gs/training"))
import practical_checkpoint as ck


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def audit(worker, captured_worker, checkpoint):
    view=json.loads(worker.read_text())["result"]
    original=json.loads(captured_worker.read_text())["result"]
    capture=captured_worker.with_suffix(".private.npz")
    native=worker.with_suffix(".private.npz")
    assert digest(capture)==original["reference_dump_sha"]==view["capture_sha256"]
    assert digest(checkpoint)==original["checkpoint_sha"]==view["checkpoint_sha256"]
    assert digest(native)==view["native_pixel_sha256"]
    assert original["row"]==view["row"] and original["id"]==view["gaussian"]
    row=view["row"]
    identity={
        "287":"32a5ca772f367322dfd723fb8e1790fe1ad8149904cfd926d3f73f3f374b3da2",
        "296":"65a01539393b4bb222c064e0120f98d810d7b6fe4151b6614461a98aadac8182"
    }[view["case"]]
    _,arrays=ck.load(checkpoint,identity)
    mean,scale,quat=[arrays["parameter_"+f][row].astype(float) for f in ("means","scales","quaternions")]
    assert all((arrays[m+"_"+f][row]==0).all() for m in ("m","v") for f in ("scales","quaternions"))
    cases={}
    with np.load(native,allow_pickle=False) as side, np.load(capture,allow_pickle=False) as data:
        p=side["pixels"]
        assert (np.diff(p.astype(int))>0).all()
        h,w=data["rgb"].shape[:2]
        assert np.all(p < h*w)
        centered=np.stack([p%w,p//w],axis=1).astype(float)-data["means"][row]
        pose=data["W2C"].astype(float)
        focal=data["intrinsics"][:2].astype(float)
        signed=np.random.default_rng(299).uniform(-1e-4,1e-4,(h,w,3)).astype(np.float32)
        for name,r in view["cases"].items():
            weights,mask=side[name+"_weights"],side[name+"_mask"]
            assert hashlib.sha256(weights.tobytes()).hexdigest()==r["weights_sha256"]
            assert hashlib.sha256(mask.tobytes()).hexdigest()==r["mask_sha256"]
            assert np.all((mask==0)|(mask==1)) and np.all(weights[mask==0]==0)
            inputs=dict(data)
            if name=="arbitrary_signed":
                inputs["cotangent"]=signed
            assert hashlib.sha256(inputs["cotangent"].tobytes()).hexdigest()==r["upstream_sha256"]
            xy, weights_ref, rgb_diff=pixel_weights(inputs,row)
            mask_same=np.array_equal(xy,centered[mask==1])
            dec=decimal_gradient(mean,scale,quat,pose,focal,centered,weights)
            obs=np.array(r["direct_shape"])
            abs_err=np.abs(obs-dec)
            delta=abs_err/np.asarray(r["allowed_errors"])
            native_adj=np.asarray(r["fixed_conic_existing_adjoint"])
            entry=dict(native_support_equals_cpu=mask_same,active_count=int(mask.sum()),
                       cpu_vs_native_weight_max_abs=float(np.max(np.abs(weights[mask==1]-weights_ref))) if mask_same else None,
                       reference_touched_rgb_max_abs=rgb_diff,gradient_max_abs=float(abs_err.max()),
                       gradient_max_fraction_of_gate=float(delta.max()),
                       direct_all_shape_components_pass=bool(np.all(delta<=1)),
                       existing_fixed_order_gradient_max_abs=float(np.max(np.abs(native_adj-dec))),
                       existing_fixed_order_failing_components=int(np.sum(np.abs(native_adj-dec)>r["allowed_errors"])))
            if name=="loss":
                params=np.r_[scale,quat]
                rates=np.array([.005]*3+[.001]*4)
                def step(g):
                    return params-rates*.1*g/(np.sqrt(.001*g*g)+1e-8)
                expected,observed,existing=map(step,(dec,obs,native_adj))
                tol=8e-6+3e-4*np.abs(expected)
                entry.update(next_shape_max_abs=float(np.max(np.abs(observed-expected))),
                             next_shape_max_fraction_of_gate=float(np.max(np.abs(observed-expected)/tol)),
                             existing_next_shape_violations=int(np.sum(np.abs(existing-expected)>tol)))
            cases[name]=entry
    return dict(case=view["case"],worker_sha256=digest(worker),capture_sha256=digest(capture),
                native_pixel_sha256=digest(native),cases=cases)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--case",action="append",nargs=3,metavar=("P299_WORKER","P297_WORKER","CHECKPOINT"),type=Path,required=True)
    print(json.dumps([audit(*args) for args in ap.parse_args().case],indent=2,allow_nan=False))
