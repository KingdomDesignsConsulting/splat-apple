"""Synthetic whole-render finite differences and original checkpoint pixel VJP diagnostics."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
sys.path.insert(0,str(ROOT/"mlx_gs"/"training"))
import practical_checkpoint as ck
from gradient_reference import project, render
from phase298_pixel_shape_vjp import projected_axes, shape_vjp, pixel_weights


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def synthetic():
    angles=np.array([.9,.1,-.2,.3])
    means=np.array([[-.25,.08,2.1],[.05,-.04,2.2],[.2,-.1,2.4]])
    scales=np.array([[-1.,-1.4,-.9],[-.6,-1.7,-1.3],[-1.3,-1.,-.8]])
    quats=np.array([angles,np.roll(angles,1),np.roll(angles,2)])
    opacities=np.array([[.2],[-.3],[.6]])
    sh=np.array([[[-.1,.5,.8]],[[.5,-.2,.4]],[[.8,.4,-.2]]])
    values=(means,scales,quats,opacities,sh)
    pose=np.eye(4)
    intr=(5.1,4.7,3.2,3.1)
    ids=np.arange(3); offsets=np.array([0,3])
    tile,h,w=8,7,8
    def image(variables):
        return render((*project(variables,pose,intr),np.zeros(3)),ids,offsets,h,w,tile)
    xy,q,op,col=project(values,pose,intr)
    base=dict(means=xy,conics=q,opacity=op,colors=col,ids=ids,offsets=offsets,tile_size=tile,rgb=image(values))
    errors=[]
    for upstream in (np.random.default_rng(298).normal(size=(h,w,3)),
                     np.sin(np.arange(h*w*3).reshape(h,w,3))):
        base["cotangent"]=upstream
        for row in range(len(means)):
            pixels,weights,rgb_error=pixel_weights(base,row)
            assert rgb_error < 1e-13
            direct=shape_vjp(pixels,weights,*projected_axes(means[row],scales[row],quats[row],pose,intr[:2]))
            single=shape_vjp(pixels,weights,*projected_axes(means[row],scales[row],quats[row],pose,intr[:2]),dtype=np.float32)
            np.testing.assert_allclose(single,direct,atol=2e-6,rtol=3e-5)
            numerical=[]
            eps=2e-5
            for field in (1,2):
                for col in range(values[field].shape[1]):
                    plus=[a.copy() for a in values]; minus=[a.copy() for a in values]
                    plus[field][row,col]+=eps; minus[field][row,col]-=eps
                    numerical.append(np.sum((image(plus)-image(minus))*upstream)/(2*eps))
            np.testing.assert_allclose(direct,numerical,atol=3e-8,rtol=5e-6)
            errors.extend(abs(direct-numerical))
    return dict(asserted_components=len(errors),max_absolute_error=float(max(errors)),
                atol=3e-8,rtol=5e-6)


def captured(worker,checkpoint):
    parent=json.loads(worker.read_text())["result"]
    dump=worker.with_suffix(".private.npz")
    if digest(dump)!=parent["reference_dump_sha"] or digest(checkpoint)!=parent["checkpoint_sha"]:
        raise ValueError("Capture or checkpoint digest changed")
    with checkpoint.open("rb") as fp:
        if fp.read(len(ck.MAGIC))!=ck.MAGIC:
            raise ValueError("Unexpected format")
        n=int.from_bytes(fp.read(4),"little")
        fp.read(32)
        if not 0<n<=ck.MAX_HEADER:
            raise ValueError("Unexpected checkpoint header size")
        identity=json.loads(fp.read(n))["identity"]
    _,arrays=ck.load(checkpoint,identity)
    row=parent["row"]
    if int(arrays["ids"][row])!=parent["id"] or int(arrays["parents"][row])!=parent["parent"]:
        raise ValueError("Capture lineage differs")
    fields=[arrays["parameter_"+f][row].astype(float) for f in ck.FIELDS]
    with np.load(dump,allow_pickle=False) as data:
        pose=data["W2C"].astype(float); intr=data["intrinsics"].astype(float)
        axes,dq=projected_axes(*fields[:3],pose,intr[:2])
        pixels,weights,rgb_error=pixel_weights(data,row)
        direct=shape_vjp(pixels,weights,axes,dq)
        fp32=shape_vjp(pixels,weights,axes,dq,dtype=np.float32)
        # Hold the rounded captured conic fixed to quantify the influence of
        # forward projection roundoff on the local inverse differential.
        captured_conic=data["conics"][row].astype(float)
        captured_dual=pixels @ captured_conic
        columns=captured_dual @ axes
        weighted=weights[:,None]*columns
        captured_conic_shape=np.r_[np.sum(weighted*columns,axis=0),
                                   [np.sum(weighted*(captured_dual@rotation)) for rotation in dq]]
        # Independent check of its continuous-logscale/quat geometry by complex
        # step on a literal 2x2 solve. Never perturb a threshold or the tile list.
        reference=[]
        for field in (1,2):
            for col in range(fields[field].size):
                variables=[a[None].astype(complex) for a in fields]
                variables[field][0,col]+=1e-20j
                q=project(variables,pose,intr)[1][0]
                power=-.5*np.einsum("pi,ij,pj->p",pixels,q,pixels)
                reference.append(float(weights@power.imag/1e-20))
        # The existing float64 oracle uses np.linalg.inv on highly conditioned
        # matrices. Preserve discrepancies as evidence; the synthetic fixture
        # supplies the independent whole-render contract.
        difference=np.asarray(reference)-direct
        native=np.array([s["grad"] for pair in parent["pairs"] for s in pair["reads"]])
    index=slice(0,3) if parent["field"]=="scales" else slice(3,7)
    return dict(case=parent["case"],checkpoint_sha256=parent["checkpoint_sha"],capture_sha256=digest(dump),
                row=row, stable_id=parent["id"],camera=parent["camera_name"],active_pixels=len(pixels),
                max_touched_tile_rgb_disagreement=rgb_error,
                shape_fields=["scales","quaternions"],direct=direct.tolist(),factored_float32=fp32.tolist(),independent_complex_step=reference,
                captured_conic_local_derivative=captured_conic_shape.tolist(),
                max_shape_disagreement=float(max(abs(difference))),observed_field=parent["field"],
                direct_observed_field=direct[index].tolist(),native_component_min=native.min(axis=0).tolist(),
                native_component_max=native.max(axis=0).tolist())


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case",action="append",nargs=2,metavar=("WORKER","CHECKPOINT"),type=Path,default=[])
    args=parser.parse_args()
    print(json.dumps(dict(synthetic=synthetic(),originals=[captured(*v) for v in args.case]),indent=2,allow_nan=False))
