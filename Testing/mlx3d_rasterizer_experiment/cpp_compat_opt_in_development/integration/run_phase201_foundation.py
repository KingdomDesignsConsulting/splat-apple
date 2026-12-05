"""Source-bound scaling, stage attribution and real-image training trials."""
import hashlib
import json
from pathlib import Path
import struct
import sys
from statistics import median
from time import perf_counter

from phase138_checkpoint import hash_inventory
from phase140_gpu_lease import require_inherited_lease
from phase147_evidence import indexed
from phase166_scene_inputs import asset_root, colmap, load_manifest, view
from phase191_training_lease import run_campaign
from phase199_real_training_inputs import DATA_ROOT
from qualification_common import ROOT, digest, invariants, inventory, memory_pressure_gate, metadata, write_report
from run_phase164_dense import memory, parser
from run_phase192_training import FIELDS, RATES, digest_arrays
from run_phase200_training import live_guard


def records(name):
    cfg=load_manifest()[name]
    root=asset_root()/DATA_ROOT[name]
    sparse=root/"sparse/0"
    poses=colmap(sparse)
    # Match exact original filenames. A uniform index spread gives fixed held-out views.
    selected=[poses[round(i*(len(poses)-1)/11)] for i in range(12)]
    files=[root/"images"/v["name"] for v in selected]
    return cfg,sparse,selected,files


def assets(name):
    _,sparse,cameras,files=records(name)
    paths=[sparse/(k+".bin") for k in ("points3D","images","cameras")]+files
    sha={f.name:digest(f) for f in paths}
    return hashlib.sha256(json.dumps(sha,sort_keys=True).encode()).hexdigest(),sha,[c["id"] for c in cameras]


def jobs(phase):
    if phase in ("204","227","228"):
        return [dict(kind="real",workload=name,density="calibrated",mode=mode,block=i,seed=20401+i,
                     n=2048,w=128,h=96,steps=steps,cameras=12,sh_degree=0,population="fixed",
                     gpu_ceiling=35,asset_sha=assets(name)[0])
                for i,name in enumerate(("fern","bonsai"))
                for mode,steps in (
                    (("native",240),("calibrated",240)) if phase=="204" else
                    (("native",600),("calibrated",600)) if phase=="227" else
                    (("calibrated",900),))]
    jobspec=[
        (64,48,36,.11,("native","reference")),
        (64,128,128,.11,("reference","native")),
        (1024,128,128,.07,("native",)),
        (4096,128,128,.025,("native",)),
        (4096,128,128,.14,("native",)),
        (4096,256,256,.035,("native",)),
        (10000,256,256,.035,("bounded",)),
        (25000,256,256,.025,("bounded",)),
        (50000,512,512,.018,("bounded",)),
    ]
    return [dict(kind="scale",workload=f"{n}x{w}x{h}",density=f"s{scale}",mode=mode,block=i,seed=20101+i,
                 n=n,w=w,h=h,footprint=scale,steps=10,cameras=4,sh_degree=0,population="fixed",gpu_ceiling=35)
            for i,(n,w,h,scale,modes) in enumerate(jobspec) for mode in modes
            if mode!="bounded" or phase=="221"]


def synthetic(mx,np,job):
    from mlx_gs.training.trainer import Camera
    rng=np.random.default_rng(job["seed"])
    n,w,h=job["n"],job["w"],job["h"]
    arrays=[
        rng.uniform([-.9,-.7,2.3],[.9,.7,4.1],(n,3)),
        np.log(job["footprint"])+rng.uniform(-.3,.3,(n,3)),
        rng.normal([1,0,0,0],.03,(n,4)),rng.uniform(-1.6,.4,(n,1)),
        rng.uniform(-1.25,1.25,(n,1,3)),
    ]
    params={k:mx.array(v.astype(np.float32)) for k,v in zip(FIELDS,arrays)}
    cameras=[]
    for x in (-.19,0,.17,.28):
        pose=np.eye(4,dtype=np.float32)
        pose[0,3]=x
        cameras.append(Camera(w,h,.85*w,.89*w,w/2,h/2,mx.array(pose)))
    teacher=dict(params,opacities=params["opacities"]+.24,sh_coeffs=params["sh_coeffs"]+.19)
    return params,cameras,teacher,None


def real(mx,np,job):
    from PIL import Image
    from mlx_gs.core.gaussians import init_gaussians_from_pcd
    mode,name=job["mode"],job["workload"]
    cfg,sparse,rows,files=records(name)
    identity,file_shas,ids=assets(name)
    if identity!=job["asset_sha"]:
        raise ValueError("Real fixture source changed")
    record=struct.Struct("<QdddBBBdQ")
    points=[]
    with (sparse/"points3D.bin").open("rb") as fp:
        n=struct.unpack("<Q",fp.read(8))[0]
        if not 0<n<=1_000_000:
            raise ValueError("Unexpected COLMAP population")
        for _ in range(n):
            _,x,y,z,r,g,b,_,track=record.unpack(fp.read(record.size))
            points.append((x,y,z,r,g,b))
            fp.seek(8*track,1)
    values=np.array(points,dtype=np.float32)
    xyz=((values[:,:3]-np.asarray(cfg["centroid"]))*cfg["scale"]).astype(np.float32)
    w,h=job["w"],job["h"]
    cameras=[view(row,cfg,w,h,mx,np) for row in rows]
    mask=np.zeros(len(xyz),dtype=bool)
    for i,c in enumerate(cameras):
        if i%4==3:
            continue
        pose=np.asarray(c.W2C)
        p=xyz@pose[:3,:3].T+pose[:3,3]
        z=np.maximum(p[:,2],.01)
        x=c.fx*p[:,0]/z+c.cx
        y=c.fy*p[:,1]/z+c.cy
        mask|=(p[:,2]>.1)&(x>=0)&(x<w)&(y>=0)&(y<h)
    pool=np.flatnonzero(mask)
    rng=np.random.default_rng(job["seed"])
    chosen=np.sort(rng.choice(pool,job["n"],replace=False))
    data=init_gaussians_from_pcd(xyz[chosen],np.clip(values[chosen,3:]/255,.02,.98))
    params=dict(vars(data))
    if mode=="calibrated":
        # Exact nearest-neighbor distances for the small selected cloud, chunked on CPU.
        p=xyz[chosen]
        nearest=[]
        for start in range(0,len(p),128):
            distance=np.sum((p[start:start+128,None,:]-p[None,:,:])**2,axis=-1)
            distance[np.arange(len(distance)),start+np.arange(len(distance))]=np.inf
            nearest.extend(np.sqrt(distance.min(axis=1)))
        radius=np.clip(np.asarray(nearest)*.9,.003,.075)
        params["scales"]=mx.array(np.log(radius[:,None]*np.ones((1,3))).astype(np.float32))
    else:
        params["scales"]=mx.full((job["n"],3),-2.9,dtype=mx.float32)
    params["opacities"]=mx.full((job["n"],1),-.25,dtype=mx.float32)
    targets=[]
    for file in files:
        with Image.open(file) as image:
            rgb=np.asarray(image.convert("RGB").resize((w,h),Image.Resampling.LANCZOS),np.float32)/255
        targets.append(mx.array(rgb))
    evidence=dict(sha=identity,files=file_shas,camera_ids=ids,selected_cloud=digest_arrays(np,[xyz[chosen]]))
    return params,cameras,targets,evidence


def probe(mx,params,target,camera,raster):
    from mlx_gs.renderer.projected_metal import composite
    from mlx_gs.training.differentiable import inverse,loss_for,project,tile_plan
    from mlx_gs.renderer.rasterizer import TILE_SIZE
    def geometry(*args):
        p=dict(zip(FIELDS,args))
        means,cov,r,vis,z,color=project(p,camera)
        return means,inverse(cov),mx.sigmoid(p["opacities"]),color,r,vis,z
    tick=perf_counter()
    projected=geometry(*params.values())
    mx.eval(projected)
    projection_ms=(perf_counter()-tick)*1000
    m,q,o,c,r,vis,z=projected
    plan=tile_plan
    if raster=="bounded":
        from mlx_gs.training.bounded_tiles import tile_plan as plan
    tick=perf_counter()
    ids,offsets=plan(m,r,vis,z,camera.H,camera.W)
    mx.eval(ids,offsets)
    tile_ms=(perf_counter()-tick)*1000
    bg=mx.zeros((3,),dtype=mx.float32)
    def pixels(*args):
        return composite(*args,ids,offsets,bg,camera.H,camera.W,TILE_SIZE)
    tick=perf_counter()
    image=pixels(m,q,o,c)
    mx.eval(image)
    forward=(perf_counter()-tick)*1000
    tick=perf_counter()
    loss,u=mx.value_and_grad(lambda im:loss_for(im,target))(image)
    mx.eval(loss,u)
    image_loss=(perf_counter()-tick)*1000
    tick=perf_counter()
    _,g=mx.vjp(pixels,[m,q,o,c],[u])
    mx.eval(g)
    compositor_vjp=(perf_counter()-tick)*1000
    tick=perf_counter()
    _,g3=mx.vjp(lambda *args:geometry(*args)[:4],list(params.values()),g)
    mx.eval(g3)
    return dict(projection_ms=projection_ms,tile_sort_ms=tile_ms,forward_ms=forward,
                loss_and_image_vjp_ms=image_loss,forward_with_vjp_ms=compositor_vjp,
                projection_with_vjp_ms=(perf_counter()-tick)*1000,interactions=ids.size)


def qualify(mx,np,optim,job):
    from mlx_gs.training.differentiable import loss_for,render as native
    from mlx_gs.training.losses import ssim
    from mlx_gs.training.mlx_training_reference import render as reference
    from mlx_gs.training.training_session import Session
    started=perf_counter()
    if job["kind"]=="scale":
        params,cameras,teacher,asset=synthetic(mx,np,job)
        # A bounded target image is shared by matched configurations.
        targets=[mx.full((job["h"],job["w"],3),.19,dtype=mx.float32) for c in cameras]
        train_views=list(range(len(cameras)-1))
        held=[len(cameras)-1]
    else:
        params,cameras,targets,asset=real(mx,np,job)
        held=[i for i in range(len(cameras)) if i%4==3]
        train_views=[i for i in range(len(cameras)) if i not in held]
    mx.eval(params,targets,[c.W2C for c in cameras])
    setup_ms=(perf_counter()-started)*1000
    mode=job["mode"]
    renderer=reference if mode=="reference" else native
    if mode=="bounded":
        from mlx_gs.training.bounded_tiles import render as renderer
    identity=digest_arrays(np,[*params.values(),*targets,*[c.W2C for c in cameras]])
    adam={k:optim.Adam(rate) for k,rate in zip(FIELDS,RATES)}
    def objective(p,cam,target):
        image=renderer(p,cam)
        return loss_for(image,target),image
    def quality():
        out=[]
        for camera,target in zip(cameras,targets):
            im=renderer(params,camera)
            values=(loss_for(im,target),mx.mean(mx.square(im-target)),ssim(im[None],target[None]))
            mx.eval(values)
            loss,mse,sim=(float(x.item()) for x in values)
            out.append(dict(loss=loss,psnr=-10*np.log10(max(mse,1e-10)),ssim=sim))
        return dict(train={k:float(np.mean([out[i][k] for i in train_views])) for k in out[0]},
                    held={k:float(np.mean([out[i][k] for i in held])) for k in out[0]})
    initial_clock=perf_counter()
    initial=quality()
    initial_ms=(perf_counter()-initial_clock)*1000
    a=perf_counter()
    steps,curve=[],[]
    recovery=None
    for i in range(job["steps"]):
        j=train_views[i%len(train_views)]
        tick=perf_counter()
        (loss,image),g=mx.value_and_grad(lambda p:objective(p,cameras[j],targets[j]))(params)
        params={k:adam[k].apply_gradients({k:g[k]},{k:params[k]})[k] for k in FIELDS}
        all_arrays=[loss,image,*params.values(),*g.values(),
                    *(adam[k].state[k][m] for k in FIELDS for m in ("m","v"))]
        finite=mx.all(mx.stack([mx.all(mx.isfinite(x)) for x in all_arrays]))
        mx.eval(params,g,loss,image,[o.state for o in adam.values()],finite)
        if not finite.item():
            raise FloatingPointError("Nonfinite training state")
        ms=(perf_counter()-tick)*1000
        row=dict(ms=ms,loss=float(loss.item()),view=j,memory=memory(mx))
        steps.append(row)
        if (i+1)%60==0:
            live_guard()
            curve.append(dict(step=i+1,elapsed_ms=(perf_counter()-a)*1000,quality=quality()))
        if job["steps"]>=900 and i in (299,599):
            from tempfile import TemporaryDirectory
            from run_phase200_training import state_arrays,checkpoint_test
            original=Session(params,identity)
            original.optimizers,original.steps=adam,i+1
            after=train_views[(i+1)%len(train_views)]
            proof=checkpoint_test(mx,np,original,identity,targets[after],cameras[after])
            expected=proof.pop("next_parameters")
            # Continue through a restored checkpoint, and compare to the independently loaded next step.
            with TemporaryDirectory(prefix="phase228-") as folder:
                path=Path(folder)/"state.npz"
                original.save(path)
                restored=Session.load(path,identity)
                for before,rest in zip(state_arrays(original),state_arrays(restored)):
                    np.testing.assert_array_equal(np.asarray(before),np.asarray(rest))
                params,adam=restored.params,restored.optimizers
            proof["resume_expected"]=expected
            recovery=(recovery or [])+[proof]
        elif recovery and i in (300,600):
            expected=recovery[-1].pop("resume_expected")
            for k in FIELDS:
                np.testing.assert_allclose(np.asarray(params[k]),expected[k],atol=5e-6,rtol=2e-4)
    elapsed=(perf_counter()-a)*1000
    final=quality()
    probes=[probe(mx,params,targets[0],cameras[0],mode) for _ in range(3)] if job["kind"]=="scale" else []
    return dict(identity=identity,asset=asset,steps=steps,initial=initial,final=final,curve=curve,
                elapsed_ms=elapsed,setup_ms=setup_ms,initial_quality_ms=initial_ms,probe=probes,
                recovery=recovery,memory_free_end=memory_pressure_gate(),
                parameter_sha=digest_arrays(np,params.values()),
                adam_sha=digest_arrays(np,[adam[k].state[k][m] for k in FIELDS for m in ("m","v")]))


def worker(args):
    require_inherited_lease()
    sys.path.insert(0,str(ROOT))
    import mlx.core as mx
    import mlx.optimizers as optim
    import numpy as np
    job=json.loads(args.worker)
    mx.set_cache_limit(6*2**30)
    result=qualify(mx,np,optim,job)
    write_report(args.out,dict(status="PASS",job=job,invariants=invariants(),runtime=metadata(),
        dependency_inventory_sha=hash_inventory(inventory()),result=result,
        output_checksums={k:result[k] for k in ("adam_sha","parameter_sha")}))
    return 0


def summarize(rows,phase):
    data=list(indexed(rows,jobs(phase)).values())
    values=[]
    for row in data:
        j,r=row["job"],row["result"]
        if len(r["steps"])!=j["steps"]:
            raise ValueError("Incomplete training series")
        peak=max(x["memory"]["peak"] for x in r["steps"])
        warm=median(x["ms"] for x in r["steps"][2:])
        values.append(dict(job=j,identity=r["identity"],warm_ms=warm,peak_bytes=peak,
                           elapsed_ms=r["elapsed_ms"],initial=r["initial"],final=r["final"],
                           measurements=r["probe"],recovery=r["recovery"]))
    if phase in ("202","221"):
        for mode in values:
            if mode["job"]["mode"]=="reference" and not any(
                row["job"]["mode"]=="native" and row["job"]["block"]==mode["job"]["block"]
                and row["identity"]==mode["identity"] for row in values
            ):
                raise ValueError("Unmatched scaling reference")
    return values


if __name__=="__main__":
    p=parser()
    p.add_argument("--stage",choices=("202","204","221","227","228"))
    args=p.parse_args()
    if args.worker:
        sys.exit(worker(args))
    if not args.stage:
        p.error("--stage is required")
    sources=("phase166_scene_inputs.py","phase166_scene_manifest.json","phase191_training_lease.py",
             "phase199_real_training_inputs.py","run_phase192_training.py","run_phase200_training.py",
             *("../../../../mlx_gs/"+s for s in ("renderer/projected_metal.py","renderer/rasterizer.py",
                "renderer/projection.py","renderer/renderer.py","core/gaussians.py","training/losses.py",
                "training/differentiable.py","training/mlx_training_reference.py","training/training_session.py")))
    if args.stage=="221":
        sources+=("../../../../mlx_gs/training/bounded_tiles.py",)
    sys.exit(run_campaign(args,args.stage,Path(__file__).name,jobs,summarize,sources))
