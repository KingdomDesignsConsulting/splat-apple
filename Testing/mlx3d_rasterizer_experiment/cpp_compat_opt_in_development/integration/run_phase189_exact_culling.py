"""Compare exact grouped near-plane rejection through the normal renderer."""
from contextlib import ExitStack
import json
from pathlib import Path
import sys
from time import perf_counter
from types import SimpleNamespace
from unittest.mock import patch

from phase138_checkpoint import hash_inventory
from phase140_gpu_lease import require_inherited_lease
from phase147_evidence import indexed, parity
from phase166_scene_inputs import MANIFEST, load_manifest, read_scene, view
from phase187_spatial_clusters import build, visible_original
from phase188_visibility_compaction import compact, scatter_kernel
from qualification_common import ROOT, command, digest, invariants, inventory, metadata, write_report
from run_phase164_dense import launch, memory, parser, release_api, render_frame, scene, trace
from run_phase166_168_workloads import sorter_module
from run_phase181_matched_capacity import CEILING, stable_gate, verify
from run_phase183_preflight_lifecycle import DEPENDENCIES
import run_phase140_143 as harness


MODES = ("release","phase155","hierarchy")
DATASETS = ("behind","lateral","visible","ties","support","fern","bonsai")
FIELDS = ("means","scales","quaternions","opacities","sh_coeffs")


def jobs(_):
    return [dict(kind="culling",workload="mixed",density="matrix",block=block,mode=mode,
                 seed=18901+block,gpu_ceiling=CEILING,asset_manifest_sha=digest(MANIFEST))
            for block, order in enumerate((MODES,MODES[::-1])) for mode in order]


def data_and_views(mx,np,gaussians,name,seed):
    if name in ("fern","bonsai"):
        spec = load_manifest()[name]
        arrays,cameras = read_scene(spec,mx,np)
        sizes = ((960,540),(1920,1080),(2560,1440),(1920,1080),(2560,1440),(960,540))
        return gaussians(**arrays), [view(row,spec,w,h,mx,np) for row,(w,h) in zip(cameras,sizes)]
    from bench_phase49_breakdown import camera
    n = 3072 if name in ("ties","support") else 500_000
    original = scene(mx,np,gaussians,seed,n)
    points = np.asarray(original.means).copy()
    scales = original.scales
    if name=="behind":
        points[:3*n//4,2] -= 12
    elif name=="lateral":
        points[:3*n//4,0] += 20
    elif name=="ties":
        points[:,2] = 4
        points[::2,2] = -4
        points[1::8,:2] = 0
    elif name=="support":
        points[::2,2] = -4
        points[1::2,2] = 4
        points[1::2,0] = 4*(.5/.9+.002)
        points[3::4,0] *= -1
        spread = np.asarray(original.scales).copy()
        spread[1::2] = [-1.6,-3.8,-4.1]
        scales = mx.array(spread)
    sizes = ((960,540),(1920,1080),(2560,1440),(2560,1440),(2560,1440),(960,540))
    if name=="support":
        from mlx_gs.renderer.mlx3d_cpp_compat import _camera

        views = []
        for i,(w,h) in enumerate(sizes):
            pose = np.eye(4,dtype=np.float32)
            pose[0,3] = (i-2)*.004
            views.append(SimpleNamespace(W=w,H=h,fx=.9*w,fy=.9*h,cx=w/2,cy=h/2,W2C=mx.array(pose)))
        near = np.float32(_camera(views[0]).znear)
        depth_before = np.nextafter(near,np.float32(-np.inf))
        depth_after = np.nextafter(near,np.float32(np.inf))
        points[-4:] = [[0,0,depth_before],[0,0,depth_after],[.01,0,4],[-.01,0,4]]
    else:
        views = [camera(w,h,i) for i,(w,h) in enumerate(sizes)]
    data = gaussians(**dict({k:getattr(original,k) for k in FIELDS},means=mx.array(points),scales=scales))
    return data,views


def worker(args):
    require_inherited_lease()
    sys.path.insert(0,str(ROOT))
    import mlx.core as mx
    import numpy as np
    from mlx_gs.core.gaussians import Gaussians
    from mlx_gs.renderer.mlx3d_cpp_compat import _camera
    from mlx_gs.renderer.experimental_m4 import ExperimentalM4Renderer
    from workload_budgets import WorkloadBudget

    job = json.loads(args.worker)
    if job not in jobs("189") or hash_inventory(inventory())!=DEPENDENCIES:
        raise ValueError("Unexpected culling workload or pinned dependencies")
    mx.set_cache_limit(6*2**30)
    mode=job["mode"]
    if mode=="release":
        factory=release_api().PersistentCppCompatRenderer
    else:
        def factory(data):
            return ExperimentalM4Renderer(data,supported_device=True)
    engine=None
    rows=[]
    kernel=scatter_kernel(mx) if mode=="hierarchy" else None
    budget=WorkloadBudget(max_gaussians=1_000_000,max_pixels=2560*1440)
    order=DATASETS if job["block"]==0 else DATASETS[::-1]
    for name in order:
        data,views=data_and_views(mx,np,Gaussians,name,job["seed"])
        count=data.means.shape[0]
        budget.check_scene(count)
        tick=perf_counter()
        if engine is None:
            engine=factory(data)
        else:
            engine.update(data)
        if mode=="hierarchy" and count>=2048:
            clusters=build(mx,data.means)
            mx.eval(clusters.minimum,clusters.maximum,clusters.group_for_original)
        else:
            clusters=None
        setup_ms=(perf_counter()-tick)*1000
        filtered=None
        frames=[]
        for i,camera in enumerate(views):
            tick=perf_counter()
            budget.check_image(camera.W,camera.H)
            selected=engine
            kept=count
            applied=False
            if clusters is not None:
                mask=visible_original(mx,clusters,camera.W2C[2],_camera(camera).znear)
                ids,kept=compact(mx,kernel,mask)
                if ids is not None and 0<kept and kept*20<=count*17:
                    subset=Gaussians(**{k:getattr(data,k)[ids] for k in FIELDS})
                    if filtered is None:
                        filtered=factory(subset)
                    else:
                        filtered.update(subset)
                    selected=filtered
                    applied=True
            filter_ms=(perf_counter()-tick)*1000
            routes=[]
            with ExitStack() as stack:
                trace(sorter_module(selected),stack,routes)
                frame=render_frame(mx,np,selected,camera,f"{name}_{i}")
            frames.append(dict(frame,kept=kept,culled=applied,filter_ms=filter_ms,routes=routes))
        rows.append(dict(scene=name,population=count,setup_ms=setup_ms,
                         hierarchy_bytes=clusters.bytes if clusters is not None else 0,
                         frames=frames,allocator=memory(mx)))
        del filtered,clusters
    write_report(args.out,dict(status="PASS",job=job,invariants=invariants(),runtime=metadata(),
        dependency_inventory_sha=DEPENDENCIES,gpu_ceiling=CEILING,scenes=rows,
        output_checksums={f["tag"]:f["rgb"] for row in rows for f in row["frames"]},
        thermal=command(["pmset","-g","therm"])[1].strip()))
    return 0


def summarize(rows,phase):
    results=list(indexed(rows,jobs(phase)).values())
    summary=[]
    for block in range(2):
        modes={r["job"]["mode"]:r for r in results if r["job"]["block"]==block}
        reference=modes["phase155"]
        order=DATASETS if block==0 else DATASETS[::-1]
        expected=[f"{name}_{i}" for name in order for i in range(6)]
        outcomes={}
        for mode,row in modes.items():
            parity(reference["output_checksums"],row["output_checksums"],expected)
            if [f["tag"] for scene in row["scenes"] for f in scene["frames"]]!=expected:
                raise ValueError("Incorrect culling frame identities")
            scenes={}
            for item,control in zip(row["scenes"],reference["scenes"]):
                if item["scene"]!=control["scene"]:
                    raise ValueError("Mismatched scene replay")
                if [f["counts"]["active"] for f in item["frames"]] != [f["counts"]["active"] for f in control["frames"]]:
                    raise ValueError("Culling changed active projected duplicate count")
                total=item["setup_ms"]+sum(f["wall_ms"]+f["filter_ms"] for f in item["frames"])
                scenes[item["scene"]]=dict(total_ms=total,population=item["population"],
                    kept=[f["kept"] for f in item["frames"]],
                    active=[f["counts"]["active"] for f in item["frames"]],
                    capacity=[f["counts"]["sorted"] for f in item["frames"]],
                    applied=sum(f["culled"] for f in item["frames"]),hierarchy_bytes=item["hierarchy_bytes"],
                    peak=max(f["memory"]["peak"] for f in item["frames"]))
            if mode=="hierarchy" and any(scenes[name]["applied"]==0 for name in ("behind","ties","support")):
                raise ValueError("A required exact-culling fixture never applied compaction")
            outcomes[mode]=scenes
        summary.append(dict(block=block,modes=outcomes))
    return summary


if __name__=="__main__":
    args=parser().parse_args()
    if args.worker:
        sys.exit(worker(args))
    with patch.object(harness,"stable_gpu_gate",stable_gate),patch.object(harness,"verify",verify):
        sys.exit(launch(args,"189",Path(__file__).name,jobs,summarize,(
            "phase166_scene_inputs.py","phase166_scene_manifest.json","workload_budgets.py",
            "phase187_spatial_clusters.py","phase188_visibility_compaction.py",
            "run_phase181_matched_capacity.py","run_phase183_preflight_lifecycle.py",
            "run_phase164_dense.py","run_phase166_168_workloads.py",
        )))
