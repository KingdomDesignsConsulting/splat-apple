"""Independently qualify view-direction math and the SH1 render-only adapter."""
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

from phase138_checkpoint import hash_inventory
from phase140_gpu_lease import require_inherited_lease
from phase147_evidence import indexed
from qualification_common import ROOT, invariants, inventory, metadata, write_report
from run_phase164_dense import memory, parser
from run_phase192_training import digest_arrays
from run_phase201_foundation import synthetic
from run_phase231_foundation import campaign
from run_phase261_integrated import SOURCES


def jobs(stage):
    return [dict(stage=stage,kind="contract",workload="sh1",density="128x48x36",mode="sh1",
                 block=0,seed=26801,gpu_ceiling=35,n=128,w=48,h=36,footprint=.06)]


def reference(np, means, coefficients, camera, up):
    center = -camera[:3,:3].T @ camera[:3,3]
    delta = means - center
    length = np.linalg.norm(delta,axis=1,keepdims=True)
    u = delta/length
    transform = np.array(((0,-1,0),(0,0,1),(-1,0,0)),dtype=np.float64)
    c0 = 1 / (2*np.sqrt(np.pi))
    c1 = np.sqrt(3/(4*np.pi))
    basis = np.column_stack((np.full(means.shape[0], c0), c1*(u @ transform.T)))
    rgb = np.einsum("nk,nkc->nc",basis,coefficients)+.5
    up = up*((rgb>0)&(rgb<1))
    coeff_grad = np.einsum("nk,nc->nkc",basis,up)
    dir_grad = c1*(np.einsum("nkc,nc->nk",coefficients[:,1:],up) @ transform)
    mean_grad = (dir_grad-u*np.sum(dir_grad*u,axis=1,keepdims=True))/length
    return np.clip(rgb,0,1), mean_grad, coeff_grad


def exercise(mx,np,job):
    from mlx_gs.training import adaptive_session
    from mlx_gs.training.bounded_tiles import render
    from mlx_gs.training.practical_session import PopulationPolicy, PracticalSession
    from mlx_gs.training.sh1_appearance import effective_dc, render_sh1

    rng=np.random.default_rng(job["seed"])
    means=rng.uniform([-.4,-.5,1.8],[.8,.7,3.9],(64,3)).astype(np.float32)
    coeffs=rng.uniform(-.3,.3,(64,4,3)).astype(np.float32)
    # Two rows exercise the saturated lower and upper clamp at a safe margin.
    coeffs[0,0]=5
    coeffs[1,0]=-5
    up=rng.uniform(-.2,.2,(64,3)).astype(np.float32)
    measurements=[]
    for angle in (0.,.41,-.63):
        c,s=np.cos(angle),np.sin(angle)
        camera=np.array([[c,0,s,.31],[0,1,0,-.24],[-s,0,c,.11],[0,0,0,1]],np.float32)
        def color(m,k):
            dc=effective_dc(m,k,mx.array(camera))[:,0]
            return mx.clip(dc*.28209479177387814+.5,0,1)
        (rgb,),(gm,gc)=mx.vjp(color,[mx.array(means),mx.array(coeffs)],[mx.array(up)])
        expect=reference(np,means.astype(float),coeffs.astype(float),camera.astype(float),up.astype(float))
        actual=(np.asarray(rgb),np.asarray(gm),np.asarray(gc))
        for left,right in zip(actual,expect):
            np.testing.assert_allclose(left,right,atol=3e-7,rtol=1e-5)
        assert not actual[2][:2].any()
        measurements.append(dict(angle=angle,max_abs=[float(np.max(np.abs(a-b))) for a,b in zip(actual,expect)]))

    params,cameras,_,_=synthetic(mx,np,job)
    zero=mx.zeros((job["n"],3,3),dtype=mx.float32)
    extended=dict(params,sh_coeffs=mx.concatenate((params["sh_coeffs"],zero),axis=1))
    for camera in cameras[:2]:
        np.testing.assert_array_equal(np.asarray(render(params,camera)),np.asarray(render_sh1(extended,camera)))
    extension=mx.array(rng.uniform(-.10,.10,(job["n"],3,3)).astype(np.float32))
    params=dict(params,sh_coeffs=mx.concatenate((params["sh_coeffs"],extension),axis=1))
    camera=cameras[0]
    upstream=mx.array(rng.uniform(-.001,.001,(camera.H,camera.W,3)).astype(np.float32))
    (out,),gradients=mx.vjp(lambda k:render_sh1(dict(params,sh_coeffs=k),camera),[params["sh_coeffs"]],[upstream])
    direction=np.zeros((job["n"],4,3),np.float32)
    direction[:,1:,:]=rng.uniform(-.25,.25,(job["n"],3,3)).astype(np.float32)
    delta=mx.array(direction)
    assert np.max(np.abs(np.asarray(gradients[0])[:,1:,:]))>0
    epsilon=.005
    difference=(render_sh1(dict(params,sh_coeffs=params["sh_coeffs"]+epsilon*delta),camera)-
                render_sh1(dict(params,sh_coeffs=params["sh_coeffs"]-epsilon*delta),camera))/(2*epsilon)
    finite_difference=float(mx.sum(difference*upstream).item())
    vjp=float(mx.sum(gradients[0]*delta).item())
    np.testing.assert_allclose(vjp,finite_difference,atol=1e-6,rtol=.025)

    policy=PopulationPolicy(growth=0,min_points=100,max_points=256)
    session=PracticalSession(params,"phase268-sh1-no-version-two",policy,[0,1],job["seed"])
    target=mx.full(out.shape,.21,dtype=mx.float32)
    with patch.object(adaptive_session,"render",render_sh1):
        session.step(target,camera)
        pre=np.asarray(session.params["sh_coeffs"]).copy()
        session.apply_edit([1],[3],[5])
        np.testing.assert_array_equal(np.asarray(session.params["sh_coeffs"])[-3:],pre[[1,3,3]])
        for values in session.optimizers["sh_coeffs"].state["sh_coeffs"].values():
            assert not np.asarray(values)[-3:].any()
        session.step(target,cameras[1])
    with TemporaryDirectory(prefix="splat-sh1-existing-codec-") as scratch:
        try:
            session.save(Path(scratch)/"unsupported.splat")
        except ValueError as error:
            if "tensor" not in str(error).lower():
                raise
        else:
            raise AssertionError("The SH0 version-two schema silently accepted SH1")
    return dict(independent_reference=measurements,zero_higher_order_rgb_exact=True,
                renderer_vjp=vjp,renderer_fd=finite_difference,population=len(session.ids),
                sh1_child_coefficients_exact=True,version_two_checkpoint_supported=False,
                memory=memory(mx),state_sha=digest_arrays(np,[session.params["sh_coeffs"]]))


def worker(args):
    require_inherited_lease()
    sys.path.insert(0,str(ROOT))
    import mlx.core as mx
    import numpy as np
    job=json.loads(args.worker)
    if job not in jobs("268"):
        raise ValueError("Unexpected SH1 contract")
    mx.set_cache_limit(6*2**30)
    result=exercise(mx,np,job)
    write_report(args.out,dict(status="PASS",job=job,invariants=invariants(),runtime=metadata(),
        dependency_inventory_sha=hash_inventory(inventory()),result=result,
        output_checksums={"state_sha":result["state_sha"]}))
    return 0


def summarize(rows,stage):
    return [dict(job=row["job"],result=row["result"]) for row in indexed(rows,jobs(stage)).values()]


if __name__=="__main__":
    args=parser().parse_args()
    sys.exit(worker(args) if args.worker else campaign(args,"268",Path(__file__).name,jobs,summarize,
        (*SOURCES,"../../../../mlx_gs/training/sh1_appearance.py")))
