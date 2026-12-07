"""Source-bound tile timing, counterbalanced scene replay and larger baselines."""
import hashlib
from functools import lru_cache
import json
from pathlib import Path
import shlex
from statistics import median
import sys
from time import perf_counter
from unittest.mock import patch

import phase140_gpu_lease as lease
import phase191_training_lease as training_lease
import run_phase201_foundation as foundation
import run_phase226_integrated as integrated
from phase138_checkpoint import hash_inventory
from phase147_evidence import indexed
from phase166_scene_inputs import asset_root, colmap, load_manifest
from phase191_training_lease import run_campaign
from phase199_real_training_inputs import DATA_ROOT
from qualification_common import ROOT, digest, invariants, inventory, metadata, write_report
from run_phase164_dense import memory, parser
from run_phase192_training import digest_arrays


@lru_cache(maxsize=None)
def selected(scene, views):
    config = load_manifest()[scene]
    root = asset_root() / DATA_ROOT[scene]
    sparse = root / "sparse/0"
    rows = colmap(sparse)
    if len(rows) < views or views < 4:
        raise ValueError("Insufficient registered views")
    rows = [rows[round(i*(len(rows)-1)/(views-1))] for i in range(views)]
    return config, sparse, rows, [root/"images"/row["name"] for row in rows]


@lru_cache(maxsize=None)
def frame_identity(scene, views):
    cfg,sparse,rows,files=selected(scene,views)
    sha={p.name:digest(p) for p in [*(sparse/(k+".bin") for k in ("points3D","images","cameras")), *files]}
    return hashlib.sha256(json.dumps(sha,sort_keys=True).encode()).hexdigest(),sha,[r["id"] for r in rows]


def scene_job(stage, scene, mode, block, n, width, height, views, steps):
    return dict(stage=stage,kind="real",workload=scene,density=f"{n}x{width}x{height}",
                mode=mode,block=block,seed=20401+int(scene=="bonsai"),n=n,w=width,h=height,
                views=views,steps=steps,gpu_ceiling=35,initializer="native",asset_sha=frame_identity(scene,views)[0])


def jobs(stage):
    if stage=="232":
        fixtures=((4096,256,256,.035),(4096,128,128,.14),(4096,128,128,.30),(25000,256,256,.025))
        synthetic=[dict(stage=stage,kind="synthetic",workload=f"{n}x{w}x{h}",density=f"s{scale}",
                        mode="profile",block=i,seed=20106+i,n=n,w=w,h=h,footprint=scale,gpu_ceiling=35)
                   for i,(n,w,h,scale) in enumerate(fixtures)]
        return synthetic + [scene_job(stage,s,"profile",i+4,2048,128,96,12,0)
                            for i,s in enumerate(("fern","bonsai"))]
    if stage=="233":
        blocks=(("fern",("native","candidate")),("fern",("candidate","native")),
                ("fern",("tiles","loss")),("bonsai",("candidate","native")))
        return [scene_job(stage,s,m,i,2048,128,96,12,120) for i,(s,modes) in enumerate(blocks) for m in modes]
    return [scene_job(stage,s,m,i,4096,256,192,20,600)
            for i,s in enumerate(("fern","bonsai"))
            for m in (("native","candidate") if i==0 else ("candidate","native"))]


def real(mx,np,job):
    count=job["views"]
    loader=foundation.real
    with patch.object(foundation,"records",lambda scene:selected(scene,count)), \
         patch.object(foundation,"assets",lambda scene:frame_identity(scene,count)):
        return loader(mx,np,job)


def profile(mx,np,params,camera):
    from mlx_gs.renderer.projected_metal import composite
    from mlx_gs.renderer.rasterizer import TILE_SIZE
    from mlx_gs.training.bounded_tiles import MAX_INTERACTIONS, expansion, tile_plan
    from mlx_gs.training.differentiable import project,inverse

    metrics={}
    def materialize(name,compute):
        start=perf_counter()
        value=compute()
        mx.eval(value)
        metrics[name]=(perf_counter()-start)*1000
        return value

    m,q,r,v,z,c=materialize("projection_with_visibility",lambda:project(params,camera))
    cols=(camera.W+TILE_SIZE-1)//TILE_SIZE
    rows=(camera.H+TILE_SIZE-1)//TILE_SIZE
    tiles=cols*rows
    def bounds():
        def edge(axis,sign,extent):
            return mx.clip(mx.floor((m[:,axis]+sign*r)/TILE_SIZE).astype(mx.int32),0,extent-1)
        left,right=edge(0,-1,cols),edge(0,1,cols)
        top,bottom=edge(1,-1,rows),edge(1,1,rows)
        span=right-left+1
        return left,top,span,span*(bottom-top+1)*v.astype(mx.int32)

    left,top,span,counts=materialize("count",bounds)
    ends=materialize("prefix",lambda:mx.cumsum(counts))
    count=materialize("total_scalar_materialize",lambda:ends[-1])
    tick=perf_counter()
    total=int(count.item())
    metrics["already_materialized_host_read"]=(perf_counter()-tick)*1000
    if not 0<total<=MAX_INTERACTIONS:
        raise ValueError("Diagnostic view outside the actual-overlap budget")
    n=m.shape[0]
    spec=mx.array([n,cols],dtype=mx.int32)
    mx.eval(spec)
    tick=perf_counter()
    filled=expansion()(inputs=[ends,left,top,span,spec],output_shapes=[(total,)]*2,
                       output_dtypes=[mx.int32]*2,grid=(n,1,1),threadgroup=(min(n,128),1,1))
    metrics["fill_graph_submission"]=(perf_counter()-tick)*1000
    tile,ids=materialize("fill_materialization_with_allocation",lambda:filled)
    def keys():
        low,high=mx.min(z),mx.max(z)
        depth=((z[ids]-low)/(high-low+1e-6)*0xFFFFFFFF).astype(mx.uint64)
        return (tile.astype(mx.uint64)<<32)|depth
    key=materialize("depth_key",keys)
    order=materialize("sort",lambda:mx.argsort(key))
    def tile_offsets():
        occupancy=mx.zeros((tiles,),dtype=mx.int32).at[tile].add(mx.ones_like(tile))
        return mx.concatenate([mx.zeros((1,),dtype=mx.int32),mx.cumsum(occupancy)])
    offsets=materialize("offsets",tile_offsets)
    ids=materialize("gather",lambda:ids[order])
    op=mx.sigmoid(params["opacities"])
    inv=inverse(q)
    bg=mx.zeros((3,),dtype=mx.float32)
    mx.eval(op,inv,bg)
    def pixels(means,conics,opacity,color):
        return composite(means,conics,opacity,color,ids,offsets,bg,camera.H,camera.W,TILE_SIZE)
    out=materialize("forward_compositing",lambda:pixels(m,inv,op,c))
    upstream=mx.full(out.shape,.001,dtype=mx.float32)
    mx.eval(upstream)
    materialize("forward_and_backward_metadata_use",lambda:mx.vjp(pixels,[m,inv,op,c],[upstream]))
    reference_ids,reference_offsets=tile_plan(m,r,v,z,camera.H,camera.W)
    np.testing.assert_array_equal(np.asarray(ids),np.asarray(reference_ids))
    np.testing.assert_array_equal(np.asarray(offsets),np.asarray(reference_offsets))
    occupancy=np.diff(np.asarray(offsets))
    return dict(ms=metrics,visible=int(np.asarray(v).sum()),interactions=total,capacity=total,
                occupancy=[float(x) for x in np.quantile(occupancy,[0,.5,.9,.99,1])],
                metadata_bytes=4*(total+tiles+1),memory=memory(mx),rgb_sha=digest_arrays(np,[out]))


def worker(args):
    lease.require_inherited_lease()
    sys.path.insert(0,str(ROOT))
    import mlx.core as mx
    import numpy as np
    from mlx_gs.training import adaptive_session, bounded_tiles, differentiable
    from run_phase200_training import live_guard

    job=json.loads(args.worker)
    if job not in jobs(job["stage"]):
        raise ValueError("Unexpected foundation job")
    mx.set_cache_limit(6*2**30)
    mode=job["mode"]
    if mode=="profile":
        if job["kind"]=="real":
            params,cameras,_,asset=real(mx,np,dict(job,mode=job["initializer"]))
        else:
            params,cameras,_,asset=foundation.synthetic(mx,np,job)
        views=[dict(index=i,samples=[profile(mx,np,params,cameras[i]) for _ in range(3)])
               for i in (0,len(cameras)-2)]
        r=dict(views=views,asset=asset,thermal=live_guard())
        checksums={str(v["index"]):v["samples"][0]["rgb_sha"] for v in views}
    else:
        raster=differentiable.render if mode=="loss" else bounded_tiles.render
        loss=differentiable.loss_for if mode=="tiles" else adaptive_session.loss_for
        with patch.object(integrated,"real",real), patch.object(adaptive_session,"render",raster), \
             patch.object(adaptive_session,"loss_for",loss):
            r=integrated.run(mx,np,dict(job,mode="native" if mode=="native" else "candidate"))
        checksums={k:r[k] for k in ("initial_rgb_sha","state_sha")}
    write_report(args.out,dict(status="PASS",job=job,invariants=invariants(),runtime=metadata(),
        dependency_inventory_sha=hash_inventory(inventory()),result=r,output_checksums=checksums))
    return 0


def summarize(rows,stage):
    result=[]
    identities={}
    for row in indexed(rows,jobs(stage)).values():
        job,record=row["job"],row["result"]
        out=dict(job=job)
        if "views" in record:
            out["views"]=[dict(index=v["index"],stats=v["samples"][-1],
                median_ms={k:median(s["ms"][k] for s in v["samples"][1:]) for k in v["samples"][0]["ms"]})
                for v in record["views"]]
        else:
            identity=(record["identity"],record["initial_rgb_sha"])
            if identities.setdefault(job["workload"],identity)!=identity:
                raise AssertionError("Matched scene inputs or initial RGB differ")
            steps=record["steps"]
            out.update(initial=record["initial"],final=record["final"],curve=record["curve"],
                       first_ms=steps[0]["ms"],warm_ms=median(s["ms"] for s in steps[2:]),
                       elapsed_ms=record["elapsed_ms"],peak_bytes=max(s["memory"]["peak"] for s in steps))
        result.append(out)
    return result


SOURCES=("phase191_training_lease.py","run_phase201_foundation.py","run_phase226_integrated.py",
         "run_phase192_training.py","run_phase200_training.py","phase199_real_training_inputs.py",
         "phase166_scene_inputs.py","phase166_scene_manifest.json",
         *("../../../../mlx_gs/"+s for s in ("training/adaptive_session.py","training/bounded_tiles.py",
             "training/separable_loss.py","training/training_session.py","training/differentiable.py","training/losses.py",
             "renderer/projected_metal.py","renderer/projection.py","renderer/rasterizer.py","renderer/renderer.py",
             "core/gaussians.py")))

FROZEN_TRAINING={
    "adaptive_session.py":"50e8d40c55575ae2ed57d79835717bfb3c7bae7d6ea13ac27013a4355a698094",
    "bounded_tiles.py":"591df36095b630837500d5e282ee1aca5caf1f83032e34f26a03167d808db459",
    "separable_loss.py":"e5b47847dbaa0ea62b49ddccec40da67d35159c50760a8c177b6a4b2a909f9b4",
}


def campaign(args,stage,script,job_factory,summary,extra_sources=()):
    if any(digest(ROOT/"mlx_gs"/"training"/name)!=sha for name,sha in FROZEN_TRAINING.items()):
        raise ValueError("Frozen Phase 230 training source identity differs")
    original=lease.legacy_pids
    stable=training_lease.stable_gate

    def legacy_workers(table,current):
        found=set(original(table,current))
        for line in table.splitlines():
            parts=line.split(maxsplit=2)
            if len(parts)!=3 or not parts[0].isdigit() or int(parts[0])==current:
                continue
            if "/envs/triangle_splatting/bin/python" not in parts[2]:
                continue
            try:
                argv=shlex.split(parts[2])
            except ValueError:
                argv=parts[2].split()
            if any(Path(arg).name in {"benchmark.py","train_run.py","evaluate.py","monitor.py","pipeline.py",
                                      "heldout_benchmark.py","check_simd_candidate.py","compare_timing.py"}
                   and ("triangle-splatting" in arg or "triangle-dec" in arg)
                   for arg in argv[1:]):
                found.add(int(parts[0]))
        return sorted(found)

    def guarded_gate(*arguments,**options):
        lease.check_legacy()
        samples=stable(*arguments,**options)
        lease.check_legacy()
        return samples

    with patch.object(lease,"legacy_pids",legacy_workers), patch.object(training_lease,"stable_gate",guarded_gate):
        return run_campaign(args,stage,script,job_factory,summary,SOURCES+tuple(extra_sources))


if __name__=="__main__":
    p=parser()
    p.add_argument("--stage",choices=("232","233","234"))
    args=p.parse_args()
    if args.worker:
        sys.exit(worker(args))
    if args.stage is None:
        p.error("--stage is required")
    sys.exit(campaign(args,args.stage,Path(__file__).name,jobs,summarize))
