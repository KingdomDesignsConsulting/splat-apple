"""Profile the actual M4 candidate and compare it with frozen release and opt-ins."""
import argparse
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import platform
import resource
from statistics import median
import sys
import time
from types import ModuleType
from unittest.mock import patch

from phase138_checkpoint import hash_inventory
from phase140_gpu_lease import require_inherited_lease
from phase147_evidence import indexed
from qualification_common import ROOT, command, invariants, inventory, metadata, write_report
from run_phase140_143 import parent

RELEASE = "006330276a6e6737cea22f7bdd2ce5e21c2286e8"
RELEASE_SHA = "e8f9079908e0d08b28f4af125ed544c76d25b23ed572a273b8b20316db7192ec"
SIZES = {"small":(4096,640,360), "fullhd":(700000,1920,1080), "highres":(700000,2560,1440)}
MODES = ("release","host","explicit","prior","integrated")

def jobs(_):
    return [dict(kind="compare",workload=workload,density=density,block=block,
                 mode="matrix",seed=12345+block)
            for workload in SIZES for block,density in enumerate(("moderate",)*4+("sparse","dense"))]

def summarize(rows, phase):
    results = indexed(rows,jobs(phase))
    return [dict(job=row["job"],paired=row["paired"],stages=row["profile"],
                 policy_probe_us=row["policy_probe_us"]) for row in results.values()]

def worker(args):
    require_inherited_lease()
    sys.path.insert(0,str(ROOT))
    import mlx.core as mx
    import numpy as np
    from mlx_gs.core.gaussians import Gaussians
    from mlx_gs.renderer import mlx3d_cpp_compat as api
    from mlx_gs.renderer.experimental_m4 import ExperimentalM4Renderer, choose_sort
    from phase142_combined import CombinedRenderer
    from bench_phase49_breakdown import camera
    job=json.loads(args.worker)
    mx.set_cache_limit(6*2**30)
    path="mlx_gs/renderer/mlx3d_cpp_compat.py"
    rc,data,_=command(["git","show",f"{RELEASE}:{path}"])
    if rc or hashlib.sha256(data.encode()).hexdigest()!=RELEASE_SHA:
        raise ValueError("Release reference digest mismatch")
    release=ModuleType("_phase152_release")
    release.__file__=str(ROOT/path)
    exec(compile(data,release.__file__,"exec"),release.__dict__)
    release._MODULE_NAME="mlx3d.splatting._phase152_release_fast"
    n,w,h=SIZES[job["workload"]]
    density=job["density"]
    n=int(n*(0.72 if density=="sparse" else 1.0))
    rng=np.random.default_rng(job["seed"])
    extent,scale={"sparse":(1.2,.61),"moderate":(1.,1.),"dense":(.78,1.14)}[density]
    gs=Gaussians(
        means=mx.array(np.column_stack([rng.uniform(-1.8,1.8,n)*extent,
                    rng.uniform(-1.2,1.2,n)*extent,rng.uniform(2.5,7,n)]).astype(np.float32)),
        scales=mx.array((rng.uniform(-3.9,-2.7,(n,3))+np.log(scale)).astype(np.float32)),
        quaternions=mx.array(np.tile([1.,0.,0.,0.],(n,1)).astype(np.float32)),
        opacities=mx.array(rng.uniform(-1.,1.,(n,1)).astype(np.float32)),
        sh_coeffs=mx.array(rng.uniform(-.5,.5,(n,1,3)).astype(np.float32)))
    factories={
        "release":lambda:release.PersistentCppCompatRenderer(gs),
        "host":lambda:api.PersistentCppCompatRenderer(gs),
        "explicit":lambda:api.PersistentCppCompatRenderer(gs,tile_sort_impl="selective_final3_scatter512"),
        "prior":lambda:CombinedRenderer(gs,supported_device=True),
        "integrated":lambda:ExperimentalM4Renderer(gs,supported_device=True),
    }
    engines={}
    phases={}
    outputs={}
    memory=[]
    def checked(engine, cam):
        start=time.perf_counter()
        image=engine.render(cam)
        mx.eval(image)
        ms=(time.perf_counter()-start)*1000
        array=np.asarray(image)
        if array.shape!=(h,w,3) or array.dtype!=np.float32 or not np.isfinite(array).all():
            raise ValueError("Invalid RGB frame")
        mem=dict(active=mx.get_active_memory(),peak=mx.get_peak_memory(),cache=mx.get_cache_memory(),
                 rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        if mem["active"]+mem["cache"]>13*2**30:
            raise MemoryError("Combined allocator budget exceeded")
        return ms,hashlib.sha256(np.ascontiguousarray(array)).hexdigest(),mem
    def order(k):
        shift=(job["block"]+k//2)%len(MODES)
        modes=MODES[shift:]+MODES[:shift]
        return modes[::-1] if (job["block"]+k)%2 else modes
    def equal(records):
        if len(set(records.values()))!=1:
            raise ValueError("Integrated RGB parity failed")
    # Construct and take each instance's first frame in rotated process order.
    cam=camera(w,h,3)
    for name in order(0):
        start=time.perf_counter()
        engines[name]=factories[name]()
        construct=(time.perf_counter()-start)*1000
        elapsed,digest,mem=checked(engines[name],cam)
        phases[name]=dict(construction_ms=construct,first_ms=elapsed)
        outputs[name]=digest
        memory.append(dict(mode=name,tag="first",**mem))
    equal(outputs)
    checksums={"initial":outputs["release"]}
    samples=[]
    for k in range(6):
        elapsed={}
        hashes={}
        for name in order(k):
            sample=camera(w,h,3+k//2)
            if k>=2:
                sample.W2C=sample.W2C+mx.zeros((4,4),stream=mx.gpu)
            elapsed[name],hashes[name],mem=checked(engines[name],sample)
            memory.append(dict(mode=name,tag=f"warm{k}",**mem))
        equal(hashes)
        checksums[f"warm{k}"]=hashes["release"]
        samples.append(dict(order=order(k),ms=elapsed,lazy=k>=2))
    combined=engines["integrated"]
    modulus=sys.modules[api._renderer_class().__module__]
    buckets={}
    actual_routes=[]
    def measure(stage,func,*a,**kw):
        start=time.perf_counter()
        result=func(*a,**kw)
        if result is not None:
            mx.eval(result)
        buckets[stage]=buckets.get(stage,0)+(time.perf_counter()-start)*1000
        return result
    def hook(fn,stage):
        def wrap(*a,**kw):
            if stage=="ranges" and "tile_sort" not in buckets:
                measure("mlx_sort_and_mask",mx.eval,*kw["inputs"][:2])
            if stage=="scatter_scan":
                measure("radix_scan",mx.eval,*kw["inputs"][3:5])
                return measure("radix_scatter",fn,*a,**kw)
            if stage=="tile_sort":
                actual_routes.append({"kernel":fn.__name__,"slots":int(a[0].size),
                                      "tiles":a[1],"scatter_group":kw.get("scatter_group")})
                measure("mask_and_key_input",mx.eval,a[0])
            return measure(stage,fn,*a,**kw)
        return wrap
    instrument=(
        ("_cpp_compat_geometry_kernel","geometry"),
        ("_expand_kernel","depth_order_prefix_and_expand"),
        ("_radix_tile_argsort","tile_sort"),
        ("_selective_final3_argsort","tile_sort"),
        ("_radix_rank_hist_kernel","radix_histogram"),
        ("_radix_scatter_kernel","scatter_scan"),
        ("_ranges_kernel","ranges"),("_ranges_binary_kernel","ranges"),
        ("_cpp_compat_raster_kernel","compositing"))
    control,ref,_=checked(combined,camera(w,h,3))
    with ExitStack() as stack:
        for attr,stage in instrument:
            stack.enter_context(patch.object(modulus,attr,hook(getattr(modulus,attr),stage)))
        profiled,rgb,mem=checked(combined,camera(w,h,3))
    if rgb!=ref:
        raise ValueError("Profiled frame differed")
    if rgb!=checksums["initial"]:
        raise ValueError("Cold and warmed frame parity differed")
    checksums["profile"]=rgb
    memory.append(dict(mode="integrated",tag="profile",**mem))
    dims=combined.last_sort_decisions[-1]
    expected = ("_selective_final3_argsort" if dims["mode"]=="selective_final3_scatter512"
                else "_radix_tile_argsort" if dims["capacity"] >= 2**22 else None)
    if [r["kernel"] for r in actual_routes] != ([expected] if expected else []):
        raise ValueError(f"Unexpected actual sort route: {actual_routes}")
    if expected == "_selective_final3_argsort" and actual_routes[0]["scatter_group"] != 512:
        raise ValueError("Wrong scatter group for qualified route")
    start=time.perf_counter()
    for _ in range(10000):
        choose_sort(w,h,dims["tiles"],dims["capacity"])
    probe=(time.perf_counter()-start)*100
    paired={m:dict(first_ms=phases[m]["first_ms"]-phases["release"]["first_ms"],
                   warm_ms=median(r["ms"][m]-r["ms"]["release"] for r in samples))
            for m in MODES}
    write_report(args.out,dict(status="PASS",job=job,invariants=invariants(),
        runtime=metadata(),dependency_inventory_sha=hash_inventory(inventory()),release_adapter_sha=RELEASE_SHA,
        output_checksums=checksums,paired=paired,cold=phases,samples=samples,memory=memory,
        policy_probe_us=probe,actual_policy=combined.last_sort_decisions,actual_routes=actual_routes,
        profile={"instrumented_ms":profiled,"control_ms":control,"stages_ms":buckets,
                 "scope":"Host evaluation. Sort total includes nested histogram, scans and scatter; do not sum them."}))
    return 0

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--worker")
    p.add_argument("--reference",type=Path)
    p.add_argument("--out",required=True,type=Path)
    p.add_argument("--resume-from",type=Path)
    p.add_argument("--stop-after",type=int)
    p.add_argument("--attest-m4",action="store_true")
    a=p.parse_args()
    if a.worker:
        return worker(a)
    if not a.attest_m4 or platform.system()!="Darwin" or platform.machine()!="arm64":
        p.error("M4 attestation required")
    a.phase="154"
    return parent(a,worker_script=Path(__file__).name,job_factory=jobs,summary_factory=summarize,
        extra_sources=("phase147_evidence.py","phase142_combined.py","../../../../mlx_gs/renderer/experimental_m4.py"))

if __name__=="__main__":
    sys.exit(main())
