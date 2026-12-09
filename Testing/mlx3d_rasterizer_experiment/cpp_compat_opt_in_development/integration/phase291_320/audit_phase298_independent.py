"""Verify the shape VJP on a rotated, near-plane, ill-conditioned fixture using Decimal."""
import argparse
from pathlib import Path
import hashlib
import sys
from decimal import Decimal as D, localcontext
import json
import numpy as np

from phase298_pixel_shape_vjp import pixel_weights, projected_axes, shape_vjp


def as_decimal(x):
    return D.from_float(float(x))


def dot(a, b):
    return sum(x*y for x, y in zip(a, b))


def cross(a, b):
    return [a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]]


def reference(mean, scales, quaternion, pose, focal, weighted_products):
    r = [list(map(as_decimal,row[:3])) for row in pose[:3]]
    m = list(map(as_decimal, mean))
    p = [dot(row,m)+as_decimal(t) for row,t in zip(r,pose[:3,3])]
    # Rotate each local unit axis by applying q v q* in its vector cross-product form.
    norm = (dot(quaternion,quaternion)+D("1e-12")).sqrt()
    w,x,y,z = [c/norm for c in quaternion]
    u = [x,y,z]
    axes = []
    for i, log_length in enumerate(scales):
        axis = [D(int(j==i)) for j in range(3)]
        first = cross(u,axis)
        second = cross(u,first)
        rotated = [(a+2*(w*b+c))*log_length.exp() for a,b,c in zip(axis,first,second)]
        v = [dot(row,rotated) for row in r]
        axes.append([as_decimal(focal[k])*(v[k]*p[2]-p[k]*v[2])/p[2]**2 for k in (0,1)])
    xx = sum(x*x for x,y in axes)+D(".3")
    yy = sum(y*y for x,y in axes)+D(".3")
    xy = sum(x*y for x,y in axes)
    a,b,c = weighted_products
    return -(a*yy-2*b*xy+c*xx)/(2*(xx*yy-xy*xy))


def decimal_gradient(mean,s,q,pose,focal,pixels,weights):
    with localcontext() as ctx:
        ctx.prec=64
        products=[sum(as_decimal(w)*as_decimal(px[i])*as_decimal(px[j])
                      for w,px in zip(weights,pixels)) for i,j in ((0,0),(0,1),(1,1))]
        base=list(map(as_decimal, [*s,*q]))
        expected=[]
        eps=D("1e-16")
        for i in range(7):
            plus=base.copy()
            minus=base.copy()
            plus[i]+=eps
            minus[i]-=eps
            high=reference(mean,plus[:3],plus[3:],pose,focal,products)
            low=reference(mean,minus[:3],minus[3:],pose,focal,products)
            expected.append(float((high-low)/(2*eps)))
    return np.array(expected)


def test_geometry():
    angle=np.deg2rad(27.)
    pose=np.eye(4)
    pose[:3,:3]=[[np.cos(angle),0,np.sin(angle)],[0,1,0],[-np.sin(angle),0,np.cos(angle)]]
    pose[:3,3]=[.13,-.17,.042]
    mean=np.linalg.solve(pose[:3,:3],np.array([1.93,1.17,.0103])-pose[:3,3])
    focal=[218.0,214.0]
    s=np.array([-2.61,-4.2,-4.74])
    q=np.array([1.02,.17,-.11,.05])
    axes,dq=projected_axes(mean,s,q,pose,focal)
    center=(pose[:3,:3]@mean+pose[:3,3])
    xy=center[:2]/center[2]*focal+[127.5,95.5]
    y,x=np.mgrid[176:192,240:256]
    pixels=np.stack([x,y],axis=-1).reshape(-1,2)-xy
    weights=np.random.default_rng(147).normal(size=len(pixels))*2e-7
    observed=shape_vjp(pixels,weights,axes,dq)
    expected=decimal_gradient(mean,s,q,pose,focal,pixels,weights)
    np.testing.assert_allclose(observed,expected,rtol=1e-6,atol=1e-15)
    flipped=shape_vjp(pixels,weights,*projected_axes(mean,s,-q,pose,focal))
    np.testing.assert_allclose(flipped,observed*np.array([1,1,1,-1,-1,-1,-1]),rtol=1e-10,atol=1e-16)
    return dict(precision_decimal_digits=64,covariance_condition=float(np.linalg.cond(axes@axes.T+.3*np.eye(2))),
                geometry_components=7, max_error=float(np.max(np.abs(observed-expected))),quaternion_sign_parity=True)


def test_support():
    # Reverse the target and blocker order across two partial edge tiles. The tenth
    # opaque blocker crosses the transmittance cutoff and is itself excluded.
    means=np.array([[1., 0.]]*11)
    colors=np.array([[.8,.3,.6]]+[[.2,.4,.3]]*10)
    tiles=np.array([*range(11),*range(1,11),0])
    data=dict(rgb=np.zeros((1,3,3)),tile_size=2,ids=tiles,offsets=np.array([0,11,22]),
              means=means,conics=np.zeros((11,2,2)),opacity=np.ones((11,1)),colors=colors,
              cotangent=np.ones((1,3,3)))
    a=-np.expm1(-1)
    data["rgb"][0,:2]=a*colors[0]+np.exp(-1)*(1-np.exp(-8))*colors[1]
    data["rgb"][0,2]=(1-np.exp(-9))*colors[1]
    pixels,weights,error=pixel_weights(data,0)
    assert len(pixels)==2 and error<1e-14 and np.all(weights>0)
    return dict(touched_tiles=2,active_target_pixels=2,render_error=error)


def captured(worker,private):
    sys.path.insert(0,str(Path(__file__).resolve().parents[5]/"mlx_gs/training"))
    import practical_checkpoint as ck
    receipt=json.loads(worker.read_text())["result"]
    dump=worker.with_suffix(".private.npz")
    case=receipt["case"]
    expected={
        "296": ("65a01539393b4bb222c064e0120f98d810d7b6fe4151b6614461a98aadac8182",
                "a4c080e7abe04b7441be708022fa2f1047675019231b4f533b3a4cb5575a0f3a"),
        "287": ("32a5ca772f367322dfd723fb8e1790fe1ad8149904cfd926d3f73f3f374b3da2",
                "05e071131b2166d57857b50df9425f9428af9325c07676eaedf9d8944abe014c")
    }
    identity,sha=expected[case]
    assert hashlib.sha256(private.read_bytes()).hexdigest()==receipt["checkpoint_sha"]==sha
    assert hashlib.sha256(dump.read_bytes()).hexdigest()==receipt["reference_dump_sha"]
    _,arrays=ck.load(private,identity)
    row=receipt["row"]
    assert int(arrays["ids"][row])==receipt["id"]
    mean,s,q=[arrays["parameter_"+f][row].astype(float) for f in ("means","scales","quaternions")]
    with np.load(dump,allow_pickle=False) as data:
        pose=data["W2C"].astype(float)
        focal=data["intrinsics"][:2].astype(float)
        pixels,weights,error=pixel_weights(data,row)
        axes,quaternion_axes=projected_axes(mean,s,q,pose,focal)
        candidate=shape_vjp(pixels,weights,axes,quaternion_axes)
        reference=decimal_gradient(mean,s,q,pose,focal,pixels,weights)
        np.testing.assert_allclose(candidate,reference,rtol=1e-6,atol=1e-15)
        return dict(case=case,checkpoint_sha256=sha,capture_sha256=receipt["reference_dump_sha"],
                    active_pixels=len(pixels),tile_rgb_max_error=error,decimal_shape_gradient=reference.tolist(),
                    max_candidate_error=float(np.max(abs(reference-candidate))),
                    covariance_condition=float(np.linalg.cond(axes@axes.T+.3*np.eye(2))))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case",action="append",nargs=2,metavar=("WORKER","CHECKPOINT"),type=Path,default=[])
    args=parser.parse_args()
    print(json.dumps(dict(geometry=test_geometry(),support=test_support(),numpy_version=np.__version__,
                          originals=[captured(*case) for case in args.case]),indent=2,allow_nan=False))
