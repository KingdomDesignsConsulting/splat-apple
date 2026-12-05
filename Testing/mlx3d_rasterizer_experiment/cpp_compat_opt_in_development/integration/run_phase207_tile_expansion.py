"""Qualify exact tile-list equivalence and benchmark the bounded expansion."""
import json
from pathlib import Path
import sys
from statistics import median

from phase138_checkpoint import hash_inventory
from phase140_gpu_lease import require_inherited_lease
from phase147_evidence import indexed
from phase191_training_lease import run_campaign
from qualification_common import ROOT, invariants, inventory, metadata, write_report
from run_phase164_dense import parser
from run_phase201_foundation import jobs as base_jobs, qualify, synthetic
from run_phase192_training import digest_arrays


def jobs(_):
    trials=[dict(kind="tile_parity",workload="tile_contract",density="exact",mode="bounded",
                 block=0,seed=20701,gpu_ceiling=35)]
    for j in base_jobs("221"):
        if j["mode"]=="bounded":
            trials.append(j)
        elif j["n"]==4096:
            modes=("native","bounded") if j["block"]%2 else ("bounded","native")
            trials.extend(dict(j,mode=mode) for mode in modes)
    return trials


def parity(mx,np):
    from mlx_gs.training.bounded_tiles import render, tile_plan
    from mlx_gs.training.differentiable import project, render as old_render, tile_plan as old_plan

    rng=np.random.default_rng(20701)
    result=[]
    for name,n,w,h in (("single",1,17,33),("ties",64,33,47),("invisible",64,64,34),
                        ("visible",1024,128,128),("dense",4096,128,128),("empty",0,17,19)):
        job=dict(n=n,w=w,h=h,seed=20701,footprint=.13)
        params,views,_,_=synthetic(mx,np,job)
        if name in ("ties","invisible"):
            raw=np.array(params["means"])
            raw[:,2]=-2 if name=="invisible" else 3
            params["means"]=mx.array(raw)
        camera=views[0]
        if n:
            m,q,r,v,z,c=project(params,camera)
        else:
            m,r,v,z=mx.zeros((0,2)),mx.zeros((0,)),mx.zeros((0,),dtype=mx.bool_),mx.zeros((0,))
        lhs=old_plan(m,r,v,z,h,w)
        rhs=tile_plan(m,r,v,z,h,w)
        for a,b in zip(lhs,rhs):
            np.testing.assert_array_equal(np.asarray(a),np.asarray(b))
        upstream=mx.array(rng.normal(0,.03,(h,w,3)).astype(np.float32))
        def run(fn):
            values,g=mx.value_and_grad(lambda p:mx.sum(fn(p,camera)*upstream))(params)
            mx.eval(values,g)
            return g
        a,b=old_render(params,camera),render(params,camera)
        np.testing.assert_array_equal(np.asarray(a),np.asarray(b))
        g1,g2=run(old_render),run(render)
        errors={}
        for key in params:
            x,y=np.asarray(g1[key]),np.asarray(g2[key])
            np.testing.assert_allclose(y,x,atol=3e-5,rtol=2e-3)
            errors[key]=float(np.max(np.abs(y-x),initial=0))
        result.append(dict(case=name,interactions=rhs[0].size,max_abs=errors,rgb_sha=digest_arrays(np,[a])))
    # The actual-list bound must trigger before the expansion buffers are allocated.
    try:
        tile_plan(mx.full((4096,2),512.),mx.full((4096,),1024.),
                  mx.ones((4096,),dtype=mx.bool_),mx.ones((4096,)),1024,1024)
    except MemoryError:
        result.append(dict(case="actual_list_cap",interactions=4096*64*64,
                           max_abs={},rgb_sha="not-allocated"))
    else:
        raise AssertionError("Actual-list cap was not enforced")
    return result


def worker(args):
    require_inherited_lease()
    sys.path.insert(0,str(ROOT))
    import mlx.core as mx
    import mlx.optimizers as optim
    import numpy as np

    job=json.loads(args.worker)
    if job not in jobs("207"):
        raise ValueError("Unexpected tile trial")
    mx.set_cache_limit(6*2**30)
    if job["kind"]=="tile_parity":
        result=dict(parity=parity(mx,np))
        checksums={r["case"]:r["rgb_sha"] for r in result["parity"] if r["case"]!="actual_list_cap"}
    else:
        result=qualify(mx,np,optim,job)
        checksums={k:result[k] for k in ("parameter_sha","adam_sha")}
    write_report(args.out,dict(status="PASS",job=job,invariants=invariants(),runtime=metadata(),
        dependency_inventory_sha=hash_inventory(inventory()),result=result,output_checksums=checksums))
    return 0


def summarize(rows,phase):
    output=[]
    identities={}
    for row in indexed(rows,jobs(phase)).values():
        j,r=row["job"],row["result"]
        if "parity" in r:
            output.append(dict(job=j,parity=r["parity"]))
        else:
            if identities.setdefault(j["block"],r["identity"])!=r["identity"]:
                raise ValueError("Mismatched input identity")
            steps=r["steps"]
            output.append(dict(job=j,warm_ms=median(x["ms"] for x in steps[2:]),
                               peak_bytes=max(x["memory"]["peak"] for x in steps),
                               probes=r["probe"],initial=r["initial"],final=r["final"]))
    return output


if __name__=="__main__":
    args=parser().parse_args()
    sources=("phase191_training_lease.py","run_phase201_foundation.py","run_phase192_training.py",
             "run_phase200_training.py","phase199_real_training_inputs.py",
             *("../../../../mlx_gs/"+s for s in ("training/bounded_tiles.py","training/differentiable.py",
                "renderer/rasterizer.py","renderer/projected_metal.py","renderer/projection.py",
                "renderer/renderer.py","core/gaussians.py","training/losses.py")))
    sys.exit(worker(args) if args.worker else run_campaign(args,"207",Path(__file__).name,jobs,summarize,sources))
