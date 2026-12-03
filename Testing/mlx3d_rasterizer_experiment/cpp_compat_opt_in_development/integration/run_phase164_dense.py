"""Recover dense QHD fallback timing with isolated and predecessor-controlled workers."""
import argparse
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import platform
import resource
from statistics import median, quantiles
import sys
import time
from types import ModuleType
from unittest.mock import patch

from phase138_checkpoint import hash_inventory
from phase140_gpu_lease import require_inherited_lease
from phase147_evidence import indexed, parity
from qualification_common import ROOT, command, digest, invariants, inventory, metadata, write_report
from run_phase140_143 import parent
from run_phase154_policy_comparison import RELEASE, RELEASE_SHA

RUNTIME = "313ce51b43a0eb41bc50e4931d8ba1b7ce517f1372f3fea9b526c26e9f8bd7dd"
MODES = ("release", "phase155")


def jobs(_):
    return [dict(kind="dense",workload=context,density="dense",block=block,mode=mode,seed=19141+block)
            for block in range(4) for context in ("fresh","predecessor")[::1 if block%2==0 else -1]
            for mode in MODES[::1 if block%2==0 else -1]]


def release_api():
    path = "mlx_gs/renderer/mlx3d_cpp_compat.py"
    rc, data, _ = command(["git","show",f"{RELEASE}:{path}"])
    if rc or hashlib.sha256(data.encode()).hexdigest()!=RELEASE_SHA:
        raise ValueError("Frozen release digest mismatch")
    release = ModuleType("_phase164_release")
    release.__file__ = str(ROOT/path)
    exec(compile(data,release.__file__,"exec"),release.__dict__)
    release._MODULE_NAME="mlx3d.splatting._phase164_release_fast"
    return release


def memory(mx):
    row = dict(active=mx.get_active_memory(),peak=mx.get_peak_memory(),cache=mx.get_cache_memory(),
               rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    if row["active"]+row["cache"] > 13*2**30:
        raise MemoryError("MLX live and cache memory exceeded 13 GiB")
    return row


def scene(mx,np,cls,seed,n):
    rng=np.random.default_rng(seed)
    return cls(means=mx.array(np.column_stack([rng.uniform(-1.8,1.8,n),rng.uniform(-1.2,1.2,n),
                    rng.uniform(2.5,7,n)]).astype(np.float32)),
               scales=mx.array(rng.uniform(-3.9,-2.7,(n,3)).astype(np.float32)),
               quaternions=mx.array(np.tile([1.,0.,0.,0.],(n,1)).astype(np.float32)),
               opacities=mx.array(rng.uniform(-1.,1.,(n,1)).astype(np.float32)),
               sh_coeffs=mx.array(rng.uniform(-.5,.5,(n,1,3)).astype(np.float32)))


def render_frame(mx,np,engine,view,tag,*,hash_rgb=True):
    before=engine._renderer._capacity
    tick=time.perf_counter()
    image=engine.render(view)
    submit=time.perf_counter()
    mx.eval(image)
    done=time.perf_counter()
    rgb=None
    if hash_rgb:
        values=np.asarray(image)
        if values.shape!=(view.H,view.W,3) or values.dtype!=np.float32 or not np.isfinite(values).all():
            raise ValueError(f"Invalid RGB for {tag}")
        rgb=hashlib.sha256(values.tobytes()).hexdigest()
    return dict(tag=tag,rgb=rgb,wall_ms=(done-tick)*1000,submit_ms=(submit-tick)*1000,
                before=before,after=engine._renderer._capacity,
                counts=dict(engine._renderer.last_frame_counts),memory=memory(mx))


def trace(module, stack, routes):
    def wrap(function,label):
        def call(keys,tiles,**opts):
            routes.append(dict(route=label,slots=int(keys.size),tiles=int(tiles),
                               scatter_group=opts.get("scatter_group")))
            return function(keys,tiles,**opts)
        return call
    for attr,label in (("_radix_tile_argsort","radix4"),("_selective_final3_argsort","final3")):
        stack.enter_context(patch.object(module,attr,wrap(getattr(module,attr),label)))


def diagnostics(engine,mx,np,view,expected):
    module=next(sys.modules[c.__module__] for c in type(engine._renderer).__mro__
                if hasattr(sys.modules.get(c.__module__),"_radix_tile_argsort"))
    routes=[]
    times={}
    def record(function,name):
        def call(*args,**kwargs):
            tick=time.perf_counter()
            if name=="sort":
                mx.eval(args[0])
                times["mask_expand_ready_ms"]=(time.perf_counter()-tick)*1000
                tick=time.perf_counter()
            result=function(*args,**kwargs)
            if result is not None:
                mx.eval(result)
            times[name]=(time.perf_counter()-tick)*1000
            return result
        return call
    with ExitStack() as stack:
        for attr,name in (("_radix_tile_argsort","sort"),("_cpp_compat_geometry_kernel","geometry"),
                          ("_cpp_compat_raster_kernel","composite")):
            stack.enter_context(patch.object(module,attr,record(getattr(module,attr),name)))
        trace(module,stack,routes)
        row=render_frame(mx,np,engine,view,"diagnostic")
    if row["rgb"]!=expected or not routes or routes[-1]["route"]!="radix4":
        raise ValueError(f"Dense route/parity check failed: {routes}")
    return dict(routes=routes,profile_ms=times)


def worker(args):
    require_inherited_lease()
    sys.path.insert(0,str(ROOT))
    import mlx.core as mx
    import numpy as np
    from mlx_gs.core.gaussians import Gaussians
    from mlx_gs.renderer import mlx3d_cpp_compat as api
    from mlx_gs.renderer.experimental_m4 import ExperimentalM4Renderer
    from bench_phase49_breakdown import camera

    job=json.loads(args.worker)
    mx.set_cache_limit(6*2**30)
    thermal_before=command(["pmset","-g","therm"])[1].strip()
    base=scene(mx,np,Gaussians,job["seed"],700000)
    dense=Gaussians(means=base.means*mx.array([.78,.78,1.]),scales=base.scales+np.log(1.14),
                    quaternions=base.quaternions,opacities=base.opacities,sh_coeffs=base.sh_coeffs)
    mx.eval(dense.means,dense.scales)
    predecessor=job["workload"]=="predecessor"
    initial=base if predecessor else dense
    release=release_api() if job["mode"]=="release" else None
    engine=release.PersistentCppCompatRenderer(initial) if release else ExperimentalM4Renderer(initial,supported_device=True)
    history=[]
    if predecessor:
        for i in range(5):
            history.append(render_frame(mx,np,engine,camera(2560,1440,3+i//2),f"moderate_{i}",hash_rgb=False))
        engine.update(dense)
    frames=[]
    camera_ms=[]
    for i in range(9):
        view=camera(2560,1440,3+i//2)
        frames.append(render_frame(mx,np,engine,view,f"dense_{i}"))
        tick=time.perf_counter()
        (release or api)._camera(view)
        camera_ms.append((time.perf_counter()-tick)*1000)
    probe=diagnostics(engine,mx,np,camera(2560,1440,3),frames[0]["rgb"])
    write_report(args.out,dict(status="PASS",job=job,invariants=invariants(),
        dependency_inventory_sha=hash_inventory(inventory()),runtime=metadata(),
        gaussian_count=700000,resolution=[2560,1440],history=history,frames=frames,
        output_checksums={r["tag"]:r["rgb"] for r in frames},probe=probe,
        camera_probe_ms=camera_ms,thermal=[thermal_before,command(["pmset","-g","therm"])[1].strip()]))
    return 0


def summarize(rows,phase):
    results=indexed(rows,jobs(phase))
    summary=[]
    for context in ("fresh","predecessor"):
        for block in range(4):
            a,b=(next(r for r in results.values() if r["job"]["workload"]==context
                      and r["job"]["block"]==block and r["job"]["mode"]==mode) for mode in MODES)
            tags=[f"dense_{i}" for i in range(9)]
            parity(a["output_checksums"],b["output_checksums"],tags)
            x,y=([f["wall_ms"] for f in r["frames"]] for r in (a,b))
            summary.append(dict(context=context,block=block,seed=a["job"]["seed"],
                first=[x[0],y[0]],warm=[median(x[1:]),median(y[1:])],
                tail=[quantiles(z[1:],n=20,method="inclusive")[-1] for z in (x,y)],
                delta=median(b-a for a,b in zip(x[1:],y[1:])),
                slots=[r["probe"]["routes"][-1]["slots"] for r in (a,b)],
                stage=[r["probe"]["profile_ms"] for r in (a,b)]))
    return summary


def launch(args, phase, worker_script, matrix, summarize, sources):
    if not args.attest_m4 or platform.system()!="Darwin" or platform.machine()!="arm64":
        raise ValueError("M4 attestation required")
    if digest(ROOT/"mlx_gs/renderer/experimental_m4.py")!=RUNTIME:
        raise ValueError("Frozen Phase 155 runtime differs")
    args.phase=phase
    return parent(args,worker_script=worker_script,job_factory=matrix,summary_factory=summarize,
        extra_sources=("phase147_evidence.py","run_phase154_policy_comparison.py",
                       "../../../../mlx_gs/renderer/experimental_m4.py",*sources))


def parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--attest-m4",action="store_true")
    p.add_argument("--worker")
    p.add_argument("--reference",type=Path)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--resume-from",type=Path)
    p.add_argument("--stop-after",type=int)
    return p


if __name__=="__main__":
    args=parser().parse_args()
    sys.exit(worker(args) if args.worker else launch(args,"164",Path(__file__).name,jobs,summarize,()))
