"""Paired dense QHD replay with synchronized stage and allocator probes."""
from contextlib import ExitStack
import gc
import json
from pathlib import Path
from statistics import median
import sys
import time
import weakref
from unittest.mock import patch

from phase138_checkpoint import hash_inventory
from phase140_gpu_lease import require_inherited_lease
from phase147_evidence import indexed, parity
from qualification_common import ROOT,command,invariants,inventory,metadata,write_report
from run_phase164_dense import launch,memory,parser,release_api,render_frame,scene,trace
from run_phase166_168_workloads import sorter_module

MODES=("release","phase155","reconstruct")


def jobs(_):
    orders=(MODES,MODES[1:]+MODES[:1],MODES[2:]+MODES[:2],MODES[::-1])
    return [dict(kind="history",workload="dense_qhd",density="dense",block=block,
                 mode=mode,seed=19141+block) for block,order in enumerate(orders) for mode in order]


def summarize(rows,phase):
    data=list(indexed(rows,jobs(phase)).values())
    matrix=[]
    for block in range(4):
        groups={r["job"]["mode"]:r for r in data if r["job"]["block"]==block}
        reference=groups["release"]
        tags=[f"dense_{i}" for i in range(7)]
        reply={}
        for mode,r in groups.items():
            parity(reference["output_checksums"],r["output_checksums"],tags)
            frames=r["frames"]
            reply[mode]=dict(first=frames[0]["wall_ms"],warm=median(f["wall_ms"] for f in frames[1:]),
                delta=median(a["wall_ms"]-b["wall_ms"] for a,b in zip(frames[1:],reference["frames"][1:])),
                update_ms=r["update_ms"],probe=r["probe"],lifecycle=r["lifecycle"])
        matrix.append(dict(block=block,modes=reply))
    return matrix


def stage_probe(mx,np,engine,view,rgb):
    module=sorter_module(engine)
    stages=[]
    routes=[]
    geometry=[]
    occupation=[]
    def wrap(fn,stage):
        def run(*args,**kwargs):
            start=time.perf_counter()
            output=fn(*args,**kwargs)
            if output is not None:
                mx.eval(output)
            stages.append(dict(stage=stage,ms=(time.perf_counter()-start)*1000,memory=memory(mx)))
            if stage=="geometry":
                geometry.append(output[-1])
            if stage=="ranges":
                occupation.append(output[0])
            return output
        return run
    with ExitStack() as stack:
        for attr,stage in (("_cpp_compat_geometry_kernel","geometry"),("_expand_kernel","expand"),
                           ("_radix_tile_argsort","sort"),("_ranges_binary_kernel","ranges"),
                           ("_ranges_kernel","ranges"),("_cpp_compat_raster_kernel","composite")):
            stack.enter_context(patch.object(module,attr,wrap(getattr(module,attr),stage)))
        trace(module,stack,routes)
        rendered=render_frame(mx,np,engine,view,"probe")
    if rendered["rgb"]!=rgb or not routes or routes[-1]["route"]!="radix4":
        raise ValueError("Instrumented dense route or pixels differ")
    count=np.asarray(geometry[-1]).astype(np.int64)
    ranges=np.asarray(occupation[-1]).astype(np.int64).reshape(-1,2)
    contributors=ranges[:,1]-ranges[:,0]
    active=int(count.sum())
    slots=routes[-1]["slots"]
    if active!=rendered["counts"]["active"] or contributors.sum()!=active:
        raise ValueError("Geometry, native duplicate and tile range counters disagree")
    return dict(route=routes[-1],stages=stages,render_ms=rendered["wall_ms"],
                projected=int(np.count_nonzero(count)),inactive_geometry=int((count==0).sum()),
                active=active,sentinels=slots-active,occupied=int(np.count_nonzero(contributors)),
                max_tile=int(contributors.max()),p95_tile=float(np.quantile(contributors,.95)),
                logical_rank_bytes=4*slots,logical_histogram_bytes=64*((slots+255)//256))


def worker(args):
    require_inherited_lease()
    sys.path.insert(0,str(ROOT))
    import mlx.core as mx
    import numpy as np
    from mlx_gs.core.gaussians import Gaussians
    from mlx_gs.renderer.experimental_m4 import ExperimentalM4Renderer
    from bench_phase49_breakdown import camera
    job=json.loads(args.worker)
    mx.set_cache_limit(6*2**30)
    lifecycle={"initial":memory(mx)}
    base=scene(mx,np,Gaussians,job["seed"],700000)
    dense=Gaussians(means=base.means*mx.array([.78,.78,1.]),scales=base.scales+np.log(1.14),
        quaternions=base.quaternions,opacities=base.opacities,sh_coeffs=base.sh_coeffs)
    mx.eval(dense.means,dense.scales)
    lifecycle["inputs"]=memory(mx)
    if job["mode"]=="release":
        factory=release_api().PersistentCppCompatRenderer
    else:
        def factory(data):
            return ExperimentalM4Renderer(data,supported_device=True)
    engine=factory(base)
    lifecycle["constructed"]=memory(mx)
    history=[render_frame(mx,np,engine,camera(2560,1440,3+i//2),f"moderate_{i}",hash_rgb=False)
             for i in range(5)]
    lifecycle["pre_update"]=memory(mx)
    prior=weakref.ref(engine._renderer)
    prior_reserve=engine._renderer._capacity
    start=time.perf_counter()
    if job["mode"]=="reconstruct":
        # Keep process and allocator history. Recreate native/adapter state.
        del engine
        engine=factory(dense)
    else:
        engine.update(dense)
    update_ms=(time.perf_counter()-start)*1000
    lifecycle["post_update"]=memory(mx)
    old_alive=prior() is not None
    inherited=engine._renderer._capacity
    frames=[render_frame(mx,np,engine,camera(2560,1440,3+i//2),f"dense_{i}") for i in range(7)]
    # Measure readback-free host telemetry separately from timed frames.
    start=time.perf_counter()
    for _ in range(1000):
        counters=dict(engine._renderer.last_frame_counts)
        reserve=engine._renderer._capacity
    lightweight_us=(time.perf_counter()-start)*1000
    probe=stage_probe(mx,np,engine,camera(2560,1440,3),frames[0]["rgb"])
    lifecycle["completed"]=memory(mx)
    del engine,base,dense
    gc.collect()
    lifecycle["released"]=memory(mx)
    write_report(args.out,dict(status="PASS",job=job,invariants=invariants(),runtime=metadata(),
        dependency_inventory_sha=hash_inventory(inventory()),frames=frames,
        output_checksums={f["tag"]:f["rgb"] for f in frames},history=history,probe=probe,
        lifecycle=lifecycle,old_native_alive=old_alive,prior_reserve=prior_reserve,
        inherited_reserve=inherited,update_ms=update_ms,lightweight_us=lightweight_us,
        lightweight_snapshot={"counts":counters,"reserve":reserve},
        thermal=command(["pmset","-g","therm"])[1].strip()))
    return 0


if __name__=="__main__":
    args=parser().parse_args()
    sys.exit(worker(args) if args.worker else launch(args,"171",Path(__file__).name,jobs,summarize,
        ("run_phase164_dense.py","run_phase166_168_workloads.py","phase166_scene_inputs.py")))
