"""Replay and compare budgeted exact rendering, culling, LOD and spatial prototypes."""
from contextlib import nullcontext
import hashlib
import json
from pathlib import Path
import sys
import time
from unittest.mock import patch

from phase138_checkpoint import hash_inventory
from phase140_gpu_lease import require_inherited_lease
from phase147_evidence import indexed
from phase166_scene_inputs import FIELDS, MANIFEST,load_manifest,read_scene,view
from phase177_geometry_prototypes import bound_probe,compare_images,exact_kernel,lod_indices
from qualification_common import HERE,ROOT,command,digest,invariants,inventory,metadata,write_report
from run_phase164_dense import launch,memory,parser,release_api,scene
from run_phase166_168_workloads import sorter_module
from workload_budgets import WorkloadBudget,WorkloadLimitError

REPLAY=HERE/"phase175_replay.json"


def jobs(_):
    recipe=json.loads(REPLAY.read_text())
    return [dict(kind="contracts",workload="api",density="contract",block=0,mode="telemetry",seed=0)] + [
            dict(kind="replay",workload=name,density=config["distribution"],block=block,
                 mode="matrix",seed=60219+block,replay=digest(REPLAY),scene_manifest=digest(MANIFEST))
            for name,config in recipe["scenarios"].items() for block in range(2)]


def summarize(rows,phase):
    all_rows=list(indexed(rows,jobs(phase)).values())
    if next(r for r in all_rows if r["job"]["kind"]=="contracts")["contracts"]["count"]!=65:
        raise ValueError("Expected 65 wrapper contracts")
    return [dict(job=r["job"],rows=r["frames"],budget=r["budget"],hierarchy=r["hierarchy"],
                quality=r["quality"],kernel_sha256=r["kernel_sha256"])
            for r in all_rows if r["job"]["kind"]=="replay"]


def sync_frame(mx,np,engine,camera,background):
    start=time.perf_counter()
    output=engine.render(camera,background=background)
    mx.eval(output)
    elapsed=(time.perf_counter()-start)*1000
    result=np.asarray(output)
    if result.shape!=(camera.H,camera.W,3) or not np.isfinite(result).all():
        raise ValueError("Invalid rendered RGB")
    sha=hashlib.sha256(result.tobytes()).hexdigest()
    return result,dict(ms=elapsed,rgb=sha,counts=dict(engine._renderer.last_frame_counts),
                       memory=memory(mx))


def fixture(mx,np,gaussians,job,config):
    if config["distribution"]=="real":
        manifest=load_manifest()[job["workload"]]
        data,poses=read_scene(manifest,mx,np)
        return data,poses,manifest
    n=config["gaussians"]
    source=scene(mx,np,gaussians,job["seed"],n)
    data={name:getattr(source,name) for name in FIELDS}
    if config["distribution"] in ("behind","boundary"):
        points=np.array(data["means"],copy=True)
        if config["distribution"]=="behind":
            points[:3*n//4,2]*=-1
            points[3*n//4:7*n//8,0]+=50
        else:
            points[:6]=np.array([[0,0,-.01],[0,0,0],[0,0,.0001],[1,0,3],[1,0,3],[3,0,3]])
            scales=np.array(data["scales"],copy=True)
            scales[3:6]=[-.5,-4,-3]
            data["scales"]=mx.array(scales)
            quat=np.array(data["quaternions"],copy=True)
            quat[5]=[.7071068,0,0,.7071068]
            data["quaternions"]=mx.array(quat)
        data["means"]=mx.array(points)
    elif config["distribution"]=="dense":
        data["means"]=data["means"]*mx.array([.78,.78,1.])
        data["scales"]=data["scales"]+np.log(1.14)
    return data,None,None


def check_budget(mx,np,factory,data,cam,bg,rgb):
    engine=factory(data,budget=WorkloadBudget(max_sorted_slots=1),telemetry=True)
    native=engine._renderer
    module=sorter_module(engine)
    evidence={}
    for case,budget in (("slots",WorkloadBudget(max_sorted_slots=1)),
                        ("duplicates",WorkloadBudget(max_duplicates=1)),
                        ("pixels",WorkloadBudget(max_pixels=1))):
        engine.budget=budget
        capacity=native._capacity
        try:
            with patch.object(module,"_expand_kernel",side_effect=AssertionError("Expansion before budget rejection")):
                engine.render(cam,background=bg)
        except WorkloadLimitError as exc:
            evidence[case]=str(exc)
        else:
            raise ValueError(f"Budget {case} did not reject")
        if engine._renderer is not native or native._capacity!=capacity:
            raise ValueError("Rejected frame changed native state")
    engine.budget=WorkloadBudget(max_gaussians=1)
    try:
        engine.update(data)
    except WorkloadLimitError as exc:
        evidence["scene"]=str(exc)
    else:
        raise ValueError("Scene limit did not reject")
    if engine._renderer is not native:
        raise ValueError("Rejected scene update replaced native state")
    # Check successful opt-in projected accounting and recovery on the same instance.
    engine.budget=WorkloadBudget(max_duplicates=2**31-1,max_sorted_slots=2**31-1)
    _,row=sync_frame(mx,np,engine,cam,bg)
    if row["rgb"]!=rgb:
        raise ValueError("Permitted render after budget rejection changed RGB")
    evidence["successful_snapshot"]=engine.last_workload
    return evidence


def contracts(args,job,adapter,budgeted):
    from run_phase124_api_contract import worker as run_contracts
    reference=args.out.with_name("phase180_contract_reference.py")
    rc,source,_=command(["git","show","6487258:mlx_gs/renderer/mlx3d_cpp_compat.py"])
    if rc:
        raise ValueError("Contract reference unavailable")
    with reference.open("x") as stream:
        stream.write(source)
    raw=args.out.with_name("phase180_contract_detail.json")
    def factory(data,**options):
        return budgeted(data,telemetry=True,**options)
    def one_shot(data,cam,background=None,**options):
        view=adapter._camera(cam)
        bg=adapter._background(background)
        return factory(data,**options)._render_prepared(view,bg)
    with patch.object(adapter,"PersistentCppCompatRenderer",factory),patch.object(adapter,"render_cpp_compat",one_shot):
        if not run_contracts(raw,reference):
            raise ValueError("Telemetry API contracts failed")
    data=json.loads(raw.read_text())
    write_report(args.out,dict(status="PASS",job=job,invariants=invariants(),runtime=metadata(),
        dependency_inventory_sha=hash_inventory(inventory()),contracts=data,
        output_checksums={"contract_detail":digest(raw)}))
    return 0


def worker(args):
    require_inherited_lease()
    sys.path.insert(0,str(ROOT))
    import mlx.core as mx
    import numpy as np
    from mlx_gs.core.gaussians import Gaussians
    from mlx_gs.renderer import mlx3d_cpp_compat as adapter
    from mlx_gs.renderer.experimental_m4 import ExperimentalM4Renderer
    from workload_telemetry_experiment import BudgetedM4Renderer
    from bench_phase49_breakdown import camera

    job=json.loads(args.worker)
    mx.set_cache_limit(6*2**30)
    def budgeted(data,**options):
        return BudgetedM4Renderer(data,supported_device=True,**options)
    if job["kind"]=="contracts":
        return contracts(args,job,adapter,budgeted)
    config=json.loads(REPLAY.read_text())["scenarios"][job["workload"]]
    data,poses,manifest=fixture(mx,np,Gaussians,job,config)
    small={key:value[:1024] for key,value in data.items()}
    def exact(data):
        return ExperimentalM4Renderer(data,supported_device=True)
    engines={"release":release_api().PersistentCppCompatRenderer(data),"phase155":exact(data),
             "telemetry":budgeted(data,telemetry=True),"near_plane":exact(data)}
    module=sorter_module(engines["near_plane"])
    kernel,kernel_sha=exact_kernel(mx,module)
    controls=tuple(engines)
    frames=[]
    hashes={}
    quality=[]
    previous={}
    replay=[]
    bound=None
    budget=None
    background=mx.array([.02,.03,.04])
    centers=np.asarray(data["means"])
    opacity=np.asarray(data["opacities"]).reshape(-1)
    max_scale=np.asarray(data["scales"]).max(axis=1)
    current=data
    for i,event in enumerate(config["events"]):
        w,h,index=event["camera"]
        if event.get("replace"):
            current=small if event["replace"]=="small" else data
            for engine in engines.values():
                engine.update(current)
        if event.get("idle_ms"):
            time.sleep(event["idle_ms"]/1000)
        cam=(view(poses[(index+job["block"])%len(poses)],manifest,w,h,mx,np)
             if poses else camera(w,h,index))
        if event.get("identity_pose"):
            cam.W2C=mx.eye(4)
        if event.get("empty_view"):
            cam.W2C=mx.array([[1.,0.,0.,0.],[0.,1.,0.,0.],[0.,0.,1.,-40.],[0.,0.,0.,1.]])
        pose=np.asarray(cam.W2C)
        tag=f"frame_{i}"
        mode_order=controls if (i+job["block"])%2==0 else controls[::-1]
        outputs={}
        records={}
        for mode in mode_order:
            context=patch.object(module,"_cpp_compat_geometry_kernel",kernel) if mode=="near_plane" else nullcontext()
            with context:
                outputs[mode],records[mode]=sync_frame(mx,np,engines[mode],cam,background)
        rgb=records["phase155"]["rgb"]
        if any(records[mode]["rgb"]!=rgb for mode in ("release","telemetry")):
            raise ValueError(f"Protected renderer or telemetry RGB mismatch: {job['workload']} {tag}")
        candidate_parity=(records["near_plane"]["rgb"]==rgb
                          and records["near_plane"]["counts"]==records["phase155"]["counts"])
        if i==0:
            budget=check_budget(mx,np,budgeted,data,cam,background,rgb)
            bound,ids=bound_probe(np,centers,pose,adapter._camera(cam).znear)
            captures=[]
            base_kernel=module._cpp_compat_geometry_kernel
            def capture(*args,**kw):
                value=base_kernel(*args,**kw)
                captures.append(value[1])
                return value
            with patch.object(module,"_cpp_compat_geometry_kernel",capture):
                out,row=sync_frame(mx,np,engines["phase155"],cam,background)
            if row["rgb"]!=rgb:
                raise ValueError("Hierarchy diagnostic changed image")
            depths=np.asarray(captures[-1])
            near=adapter._camera(cam).znear
            if np.any(depths[ids]>near):
                raise ValueError("Hierarchy rejected a native-visible depth")
            bound["native_behind"]=int(np.count_nonzero(depths<=near))
        if config.get("lod") and current is data:
            for keep in (.8,.5):
                tick=time.perf_counter()
                ids=lod_indices(np,centers,max_scale,opacity,pose,keep)
                selected={name:value[mx.array(ids)] for name,value in data.items()}
                lod=exact(selected)
                actual,record=sync_frame(mx,np,lod,cam,background)
                total_ms=(time.perf_counter()-tick)*1000
                metrics,residual=compare_images(np,actual,outputs["phase155"])
                temporal=float(np.mean(np.abs(residual-previous[keep]))) if keep in previous and previous[keep].shape==residual.shape else None
                previous[keep]=residual
                quality.append(dict(tag=tag,keep=keep,selected=len(ids),ms=total_ms,
                    baseline_ms=records["phase155"]["ms"],metrics=metrics,temporal=temporal,
                    rgb=record["rgb"],memory=record["memory"]))
        hashes[tag]=rgb
        frames.append(dict(tag=tag,rgb=rgb,modes=records,gaussians=len(current["means"]),
                           exact_culling_parity=candidate_parity,
                           telemetry=engines["telemetry"].last_workload))
        replay.append(dict(tag=tag,operation=event,w2c=pose.tolist(),intrinsics=[cam.fx,cam.fy,cam.cx,cam.cy],
                           resolution=[w,h],background=[.02,.03,.04]))
    write_report(args.out,dict(status="PASS",job=job,invariants=invariants(),runtime=metadata(),
        dependency_inventory_sha=hash_inventory(inventory()),output_checksums=hashes,frames=frames,
        replay=replay,hierarchy=bound,budget=budget,quality=quality,kernel_sha256=kernel_sha))
    return 0


if __name__=="__main__":
    args=parser().parse_args()
    sys.exit(worker(args) if args.worker else launch(args,"180",Path(__file__).name,jobs,summarize,
        ("run_phase164_dense.py","run_phase166_168_workloads.py","phase166_scene_inputs.py",
         "phase166_scene_manifest.json","workload_budgets.py","workload_telemetry_experiment.py",
         "phase177_geometry_prototypes.py","phase175_replay.json")))
