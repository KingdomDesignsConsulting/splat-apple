"""Bound the first-order native compositor and its full scene pullback."""
import json
from pathlib import Path
import sys
from time import perf_counter

from phase138_checkpoint import hash_inventory
from phase140_gpu_lease import require_inherited_lease
from phase147_evidence import indexed
from qualification_common import ROOT, invariants, inventory, memory_pressure_gate, metadata, write_report
from run_phase164_dense import memory, parser
from run_phase192_training import digest_arrays
from phase191_training_lease import run_campaign


LABELS = ("means2d","conic","opacity","rgb","background")
ATOL = (3e-6,5e-6,4e-6,3e-6,4e-6)
RTOL = (9e-4,9e-4,6e-4,4e-4,4e-4)
SCENE_ATOL = (3e-5,1e-5,9e-6,6e-6,5e-6)
SCENE_RTOL = (2e-3,2e-3,3e-3,8e-4,6e-4)


def jobs(_):
    return [dict(kind="gradient",workload="projected_3d",density="small",mode="native_mlx",
                 block=i,seed=19501+i,gpu_ceiling=35) for i in range(2)]


def projected(mx,np,seed):
    from mlx_gs.renderer.projected_metal import composite
    from mlx_gs.training.gradient_reference import render, difference, compare

    rng=np.random.default_rng(seed)
    findings=[]
    for case,n,h,w in (("one_pixel",1,1,1),("overlap",4,3,4),("empty",0,2,3),
                       ("transparent",2,3,4),("early_cutoff",24,1,1),("long_overlap",330,1,1),
                       ("tiny_footprint",2,3,4)):
        if case=="tiny_footprint":
            means=np.array([[1.01,1.02],[2.03,1.01]],dtype=np.float32)
            q=np.tile([[230.,15.],[15.,180.]],(n,1,1)).astype(np.float32)
        else:
            means=rng.uniform(.12,.65,(n,2)).astype(np.float32)
            q=np.tile([[1.3,.21],[.17,.77]],(n,1,1)).astype(np.float32)
        opacities=rng.uniform(.24,.74,(n,1)).astype(np.float32)
        if case=="early_cutoff":
            opacities.fill(.98)
        elif case=="long_overlap":
            opacities.fill(.018)
        elif case=="transparent":
            opacities[0]=.001
        colors=rng.uniform(.1,.9,(n,3)).astype(np.float32)
        bg=np.array([.12,.32,.08],np.float32)
        values=[means,q,opacities,colors,bg]
        ids=np.arange(n,dtype=np.int32)
        offsets=np.array([0,n],dtype=np.int32)
        upstream=rng.normal(0,.3,(h,w,3)).astype(np.float32)
        upstream[0,0,1]=0
        def reference(v):
            return render([np.asarray(x,dtype=np.float64) for x in v],ids,offsets,h,w,4)
        direction=[rng.normal(0,.12,x.shape) for x in values]
        def function(*args):
            return composite(*args[:4],mx.array(ids),mx.array(offsets),args[4],h,w,4)
        saved=[mx.array(v) for v in values]
        u=mx.array(upstream)
        pixel_ref=reference(values)
        errors={}
        timings=[]
        for _ in range(4):
            tick=perf_counter()
            image=function(*saved)
            mx.eval(image)
            forward_ms=(perf_counter()-tick)*1000
            tick=perf_counter()
            _,grads=mx.vjp(function,saved,[u])
            mx.eval(grads)
            timings.append([forward_ms,(perf_counter()-tick)*1000])
            if any(g.dtype!=mx.float32 for g in grads):
                raise TypeError("Unexpected native gradient dtype")
        if not np.allclose(np.asarray(image),pixel_ref,atol=4e-6,rtol=3e-5):
            raise ValueError(f"{case}: RGB exceeded the pinned training tolerance")
        def objective(args):
            return float(np.sum(reference(args)*upstream))
        if case!="long_overlap":
            expected=difference(objective,values)
            alternate=difference(objective,values,1e-4)
            for label,actual,fd,fd2,atol,rtol in zip(LABELS,grads,expected,alternate,ATOL,RTOL):
                if not compare(fd,fd2,atol*.5,rtol)["passed"]:
                    raise ValueError(f"{case}/{label}: reference is not stable across FD scales")
                errors[label]=compare(actual,fd,atol,rtol)
        hstep=2e-4
        truth=(objective([v+hstep*d for v,d in zip(values,direction)])-
               objective([v-hstep*d for v,d in zip(values,direction)]))/(2*hstep)
        observed=sum(np.sum(np.asarray(g)*d) for g,d in zip(grads,direction))
        errors["directional"]=compare(observed,truth,1e-5,2e-3)
        if case=="long_overlap":
            tail=float(np.linalg.norm(np.asarray(grads[3])[256:]))
            if tail <= 0:
                raise ValueError("Late contributors lost their gradients")
        if not all(e["passed"] for e in errors.values()):
            raise ValueError(f"{case}: {errors}")
        findings.append(dict(case=case,errors=errors,timings_ms=timings,rgb_max_abs=float(np.max(np.abs(np.asarray(image)-pixel_ref)))))
    return findings


def scene_gradients(mx,np,seed):
    from mlx_gs.training.differentiable import FIELDS, inverse, project, tile_plan
    from mlx_gs.training.gradient_reference import compare, difference, project as project64, render as render64
    from mlx_gs.training.trainer import Camera
    from mlx_gs.renderer.projected_metal import composite

    rng=np.random.default_rng(seed)
    values=[np.array(v,dtype=np.float32) for v in (
        [[-.14,.11,2.4],[.23,-.12,3.1],[.08,.07,3.7],[0,0,-3]],
        [[-1.7,-2.1,-2.5],[-1.9,-1.9,-1.9],[-2.2,-2.7,-2.0],[-2,-3,-2]],
        [[.9,.17,-.11,.19],[1.,.2,.07,-.13],[-.82,.19,-.21,.16],[1,0,0,0]],
        [[.21],[-.23],[.37],[.15]],
        [[[.3,-.2,.12]],[[-.13,.12,.4]],[[.19,.15,-.09]],[[.1,-.3,.2]]],
    )]
    reports=[]
    for angle in (0.,.19):
        c,s=np.cos(angle),np.sin(angle)
        pose=np.array([[c,0,s,.05],[0,1,0,-.02],[-s,0,c,0],[0,0,0,1]],np.float32)
        intr=(8.2,7.8,3.1,3.35)
        camera=Camera(8,8,*intr,mx.array(pose))
        p=[mx.array(v) for v in values]
        m,_,r,valid,z,_=project(dict(zip(FIELDS,p)),camera)
        ids, offsets=tile_plan(m,r,valid,z,8,8)
        raw_ids,raw_offsets=np.asarray(ids),np.asarray(offsets)
        bg=np.array([.09,.13,.02],np.float32)
        upstream=rng.normal(0,.16,(8,8,3)).astype(np.float32)
        def objective(v):
            projected=project64(v,pose.astype(np.float64),intr)
            return np.sum(render64([*projected,bg],raw_ids,raw_offsets,8,8,16)*upstream)
        def compiled(*v):
            data=dict(zip(FIELDS,v))
            means,cov,_,_,_,colors=project(data,camera)
            return composite(means,inverse(cov),mx.sigmoid(data["opacities"]),colors,ids,offsets,mx.array(bg),8,8,16)
        image,grads=mx.vjp(compiled,p,[mx.array(upstream)])
        mx.eval(image,grads)
        expected=difference(objective,values)
        scores={k:compare(g,f,a,r) for k,g,f,a,r in zip(FIELDS,grads,expected,SCENE_ATOL,SCENE_RTOL)}
        if not all(s["passed"] for s in scores.values()) or any(np.any(np.asarray(g)[-1]!=0) for g in grads):
            raise ValueError(f"3D chain rule or rejected-point zero gradient failed: {scores}")
        reports.append(dict(angle=angle,groups=scores,shape=[g.shape for g in grads],culled=list(raw_ids).count(3)==0))
    return reports


def worker(args):
    require_inherited_lease()
    sys.path.insert(0,str(ROOT))
    import mlx.core as mx
    import numpy as np
    job=json.loads(args.worker)
    if job not in jobs("195"):
        raise ValueError("Unexpected gradient job")
    mx.set_cache_limit(6*2**30)
    results={"projected":projected(mx,np,job["seed"]),"scene":scene_gradients(mx,np,job["seed"])}
    numeric=[case["rgb_max_abs"] for case in results["projected"]]
    write_report(args.out,dict(status="PASS",job=job,invariants=invariants(),runtime=metadata(),
        dependency_inventory_sha=hash_inventory(inventory()),result=results,memory=memory(mx),
        free_at_end=memory_pressure_gate(),output_checksums={"errors":digest_arrays(np,[numeric])}))
    return 0


def summarize(rows,phase):
    return [dict(job=r["job"],results=r["result"],memory=r["memory"]) for r in indexed(rows,jobs(phase)).values()]


if __name__=="__main__":
    args=parser().parse_args()
    sources=("run_phase192_training.py","phase191_training_lease.py",*("../../../../mlx_gs/"+p for p in (
        "renderer/projected_metal.py","training/gradient_reference.py","training/differentiable.py",
        "renderer/renderer.py","renderer/projection.py","renderer/rasterizer.py","core/gaussians.py")))
    sys.exit(worker(args) if args.worker else run_campaign(args,"195",Path(__file__).name,jobs,summarize,sources))
