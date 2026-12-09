"""CPU-only directional and Adam reference for the original Phase 296 scale failure."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[4] / "mlx_gs/training"))
import practical_checkpoint as ck
from gradient_reference import project

ROW = 4084


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check(condition, detail):
    if not condition:
        raise ValueError(detail)


def geometry(values, pose, intrinsics):
    means, log_scales, quat, _, _ = values
    center = pose[:3, :3] @ means[0] + pose[:3, 3]
    x, y, z = center
    fx, fy = intrinsics[:2]
    check(z > .01, "Target is behind clipping plane")
    jac = np.array([[fx / z, 0, -fx*x/z**2], [0, fy / z, -fy*y/z**2]]) @ pose[:3, :3]
    s, a, b, c = quat[0] / np.sqrt(np.sum(quat[0]**2) + 1e-12)
    axis = np.array([1 - 2*(b*b+c*c), 2*(a*b+s*c), 2*(a*c-s*b)])
    axis_projected = jac @ axis * np.exp(log_scales[0, 0])
    d_cov = 2*np.outer(axis_projected, axis_projected)
    xy, conics, _, _ = project(values, pose, intrinsics)
    conic = conics[0]
    d_conic = -conic @ d_cov @ conic
    errors = []
    for eps in (1e-3, 1e-4):
        plus = log_scales.copy()
        minus = log_scales.copy()
        plus[0, 0] += eps
        minus[0, 0] -= eps
        def perturbed(scales):
            return project((means, scales, *values[2:]), pose, intrinsics)[1][0]
        finite_diff = (perturbed(plus)-perturbed(minus))/(2*eps)
        errors.append(float(np.max(np.abs(d_conic-finite_diff))))
    check(max(errors) < 1e-11, "Analytic and finite-difference conic derivatives differ")
    radius = min(1000, math.ceil(3*np.sqrt(np.max(np.linalg.eigvalsh(np.linalg.inv(conic))))))
    return dict(center_xy=xy[0].tolist(), camera_z=float(z),
                covariance_condition=float(np.linalg.cond(conic)), radius=radius,
                dconic_dlogscale=d_conic.tolist(), central_difference_max_abs=errors), d_cov


def atom_reference(data, conic, row):
    # Projected quantities and cotangent come directly from a *separate* frozen
    # dispatch. Decisions are evaluated in float64; compare the reference image
    # with Metal on the touched tiles before interpreting the gradient.
    width = data["rgb"].shape[1]
    height = data["rgb"].shape[0]
    tile = int(data["tile_size"])
    ids, offsets = data["ids"], data["offsets"]
    columns = math.ceil(width / tile)
    inclusive_hits = np.concatenate(([0], np.cumsum(ids == row)))
    target_tiles = np.flatnonzero(np.diff(inclusive_hits[offsets]))
    check(len(target_tiles)>0, "No target interactions")
    conic_grad = np.zeros((2, 2))
    conic_abs = np.zeros((2, 2))
    max_rgb_diff = 0.
    contributions = []
    active_count = 0
    directional_fd_error = 0.
    for index in target_tiles:
        rows = ids[offsets[index]:offsets[index+1]]
        target_pos, = np.flatnonzero(rows == row)
        tx, ty = int(index % columns)*tile, int(index // columns)*tile
        yy, xx = np.mgrid[ty:min(ty+tile,height), tx:min(tx+tile,width)]
        pixels = np.stack((xx,yy),axis=-1).reshape(-1,2)
        diff = pixels[:,None,:]-data["means"][rows]
        power = -.5*np.einsum("pgi,gij,pgj->pg",diff,data["conics"][rows].astype(float),diff)
        depth = np.exp(np.minimum(power,0))*data["opacity"][rows].reshape(-1)
        alpha = -np.expm1(-depth)
        alpha[(power > 0) | (alpha < 1/255)] = 0
        trans = np.cumprod(1-alpha,axis=1)
        alpha[trans<.0001] = 0
        trans = np.column_stack((np.ones(len(pixels)),np.cumprod(1-alpha,axis=1)))
        active = alpha[:,target_pos] > 0
        active_count += int(active.sum())
        colors = data["colors"][rows].astype(float)
        rgb = (trans[:,:-1]*alpha) @ colors
        gpu = data["rgb"][yy,xx].reshape(-1,3)
        max_rgb_diff=max(max_rgb_diff,float(abs(rgb-gpu).max()))
        suffix=np.zeros_like(rgb)
        for i in range(len(rows)-1,target_pos,-1):
            a=alpha[:,i,None]
            suffix=a*colors[i]+(1-a)*suffix
        upstream=data["cotangent"][yy,xx].reshape(-1,3)
        dalpha=trans[:,target_pos]*np.sum(upstream*(colors[target_pos]-suffix),axis=1)
        dxy = diff[:,target_pos]
        da_dp = depth[:,target_pos]*(1-alpha[:,target_pos])
        per_pixel = -.5*(active*dalpha*da_dp)[:,None,None]*dxy[:,:,None]*dxy[:,None,:]
        contributions.append(per_pixel[active].astype(np.float32))
        conic_grad+=per_pixel.sum(axis=0)
        conic_abs+=abs(per_pixel).sum(axis=0)
        # Keep the original discrete support and transmittance cutoff fixed.
        direction=-.5*np.einsum("pi,ij,pj->p",dxy,conic,dxy)
        step=1e-4
        high=-np.expm1(-depth[:,target_pos]*np.exp(step*direction))
        low=-np.expm1(-depth[:,target_pos]*np.exp(-step*direction))
        expected=np.sum(per_pixel*conic)
        observed=np.sum(active*dalpha*(high-low))/(2*step)
        directional_fd_error=max(directional_fd_error,abs(float(expected-observed)))
    grouped = np.concatenate(contributions)
    # Keep each value and projection derivative fixed while changing only the
    # summation order. This diagnostic does not reproduce Metal scheduling.
    rng = np.random.default_rng(297)
    gradients = []
    for _ in range(32):
        total = np.zeros((2, 2), dtype=np.float32)
        for value in grouped[rng.permutation(len(grouped))]:
            total += value
        gradients.append(float(np.sum(total * conic)))
    return dict(tiles=target_tiles.tolist(), active_target_pixels=active_count,
                cpu_float32_32_orders_scale_range=[min(gradients), max(gradients)],
                max_reference_rgb_error=max_rgb_diff,reference_conic_vjp=conic_grad.tolist(),
                sum_abs_conic_contributions=conic_abs.tolist(),
                directional_fd_error=directional_fd_error)


def main(args):
    audit = json.loads((HERE/"phase296_physical_audit.json").read_text())
    original, = [w for w in audit["workers"] if not w["passed"]]
    worker=original["worker"]
    private=args.original / (worker+".private.splat")
    endpoint=args.original / (worker+".endpoint.json")
    check(digest(private)==original["checkpoint_sha256"] and digest(endpoint)==original["endpoint_sha256"],
          "Original checkpoint or endpoint differs")
    j=json.loads(endpoint.read_text())
    _,arrays=ck.load(private,j["identity"])
    check((int(arrays["ids"][ROW]),int(arrays["parents"][ROW]))==(5088,3793), "Lineage changed")
    initial=args.bundle / "initial_state.npz"
    check(digest(initial)=="2f8a7b911417d326162b948cc2cbeaa97df6ea4077d00793c7983a100e5f7ebd","Camera bundle differs")
    cam_index=j["sampler"]["indices"][600 % 255]
    check(cam_index==90 and j["sampler"]["step601_view"]=="DSCF5668.JPG","Camera changed")
    with np.load(initial,allow_pickle=False) as z:
        pose=z["W2C"][cam_index].astype(float)
        intr=z["intrinsics"][cam_index].astype(float)
    values=[arrays["parameter_"+f][[ROW]].astype(float) for f in ck.FIELDS]
    info,d_cov=geometry(values,pose,intr)
    check(np.all(arrays["m_scales"][ROW]==0) and np.all(arrays["v_scales"][ROW]==0),"Original moments changed")
    scale=float(values[1][0,0])
    f=audit["failure"]
    displacement=scale-np.array([f["live"],f["restored"]])
    implied=displacement*1e-8/(.005*.1-np.sqrt(.001)*abs(displacement))
    result=dict(checkpoint_sha256=original["checkpoint_sha256"], original_implied_gradients=implied.tolist(),
                projection=info, numpy_version=np.__version__)
    if args.worker:
        receipt=json.loads(args.worker.read_text())["result"]
        check(receipt["case"]=="296" and receipt["checkpoint_sha"]==original["checkpoint_sha256"],"Wrong replay case")
        err=[]
        for pair in receipt["pairs"]:
            for side in pair["reads"]:
                g=np.array(side["grad"])
                m=.1*g
                v=.001*g*g
                after=values[1][0]-.005*m/(np.sqrt(v)+1e-8)
                for expected,key in ((m,"m"),(v,"v"),(after,"after")):
                    np.testing.assert_allclose(side[key],expected,rtol=2e-6,atol=1e-20)
                err.append(abs(np.array(side["after"])-after).max())
        dump=args.worker.with_suffix(".private.npz")
        check(digest(dump)==receipt["reference_dump_sha"],"Private capture differs from replay")
        with np.load(dump,allow_pickle=False) as data:
            check(np.array_equal(data["W2C"],pose) and np.array_equal(data["intrinsics"],intr),"Dump camera differs")
            q=np.linalg.inv(data["cov"][ROW].astype(float))
            dq=-q @ d_cov @ q
            ref=atom_reference(data,dq,ROW)
            g=np.array(ref["reference_conic_vjp"])
            native=data["conic_vjp"][ROW].astype(float)
            ref.update(native_conic_vjp=native.tolist(),captured_cov_condition=float(np.linalg.cond(q)),
                       analytic_scale_gradient=float(np.sum(g*dq)),
                       analytic_scale_gradient_from_native_conic_vjp=float(np.sum(native*dq)),
                       full_geometry_analytic_scale_gradient=float(np.sum(g*np.array(info["dconic_dlogscale"]))),
                       conic_contraction_condition=float(np.sum(np.abs(g*dq))/abs(np.sum(g*dq))))
            result.update(max_replay_adam_parameter_error=float(max(err)), independent_update_checks=len(err),reference=ref,
                          replay_worker_sha256=digest(args.worker),capture_sha256=digest(dump))
    return result


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("original",type=Path)
    parser.add_argument("bundle",type=Path)
    parser.add_argument("--worker",type=Path)
    print(json.dumps(main(parser.parse_args()),indent=2,allow_nan=False))
