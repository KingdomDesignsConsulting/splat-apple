"""Measure GPU cluster traversal and stable compaction in isolated workers."""
import hashlib
import json
from pathlib import Path
from statistics import median
import sys
from time import perf_counter
from unittest.mock import patch

from phase138_checkpoint import hash_inventory
from phase140_gpu_lease import require_inherited_lease
from phase147_evidence import indexed
from phase166_scene_inputs import MANIFEST, load_manifest, read_scene, view
from phase187_spatial_clusters import build, nodes_visible, visible_original
from phase188_visibility_compaction import compact, scatter_kernel
from qualification_common import HERE, ROOT, command, digest, invariants, inventory, metadata, write_report
from run_phase164_dense import launch, memory, parser
from run_phase181_matched_capacity import CEILING, stable_gate, verify
from run_phase183_preflight_lifecycle import DEPENDENCIES
import run_phase140_143 as harness


FIXTURES = ("behind", "lateral", "visible", "fern", "bonsai")
LEAF_SIZES = (64,256,1024)
MASK_SIZES = (0,1,31,32,255,256,257,4097,100_000,500_000,700_000)
FRACTIONS = (0,.25,.5,.99,1)


def jobs(phase):
    if phase == "188":
        return [dict(kind="compaction",workload="visibility",density="matrix",block=i,mode="compare",
                     seed=18801+i,gpu_ceiling=CEILING) for i in range(2)]
    return [dict(kind="traversal",workload=fixture,density="matrix",block=i,mode="compare",
                 seed=18701+i,gpu_ceiling=CEILING,asset_manifest_sha=digest(MANIFEST))
            for i in range(2) for fixture in (FIXTURES if i==0 else FIXTURES[::-1])]


def timed(mx, fn):
    start = perf_counter()
    result = fn()
    if result is not None:
        mx.eval(result)
    return result, (perf_counter()-start)*1000


def fixture(mx, np, job):
    kind = job["workload"]
    if kind in ("fern","bonsai"):
        config = load_manifest()[kind]
        arrays, views = read_scene(config,mx,np)
        from mlx_gs.renderer.mlx3d_cpp_compat import _camera
        cameras = [view(row,config,2560,1440,mx,np) for row in views]
        return arrays["means"], [(cam.W2C[2],_camera(cam).znear,row["id"])
                                 for row,cam in zip(views,cameras)]
    rng = np.random.default_rng(job["seed"])
    points = rng.uniform(-2,2,(500_000,3)).astype(np.float32)
    points[:,2] += 6
    if kind=="behind":
        points[:375_000,2] -= 12
    elif kind=="lateral":
        points[:375_000,0] += 20
    points[:4,2] = np.array([.01-1e-7,.01,.01+1e-7,-.01],dtype=np.float32)
    poses = [mx.array([x,0,1,0],dtype=mx.float32) for x in (-.12,0,.12)]
    return mx.array(points), [(pose,.01,i) for i,pose in enumerate(poses)]


def traversal(mx,np,job):
    points,cameras = fixture(mx,np,job)
    mx.eval(points, *(pose for pose,_,_ in cameras))
    builds = []
    for leaf in LEAF_SIZES:
        start = perf_counter()
        clusters = build(mx,points,leaf)
        mx.eval(clusters.minimum,clusters.maximum,clusters.group_for_original)
        build_ms = (perf_counter()-start)*1000
        poses = []
        for pose,near,identity in cameras:
            def flat():
                return mx.sum(points*pose[:3],axis=1)+pose[3] >= near
            # A warmup per operation separates first use from steady timings.
            paths = dict(cluster_only=lambda:nodes_visible(mx,clusters,pose,near),
                         expanded=lambda:visible_original(mx,clusters,pose,near),flat=flat)
            first = {name:timed(mx,fn)[1] for name,fn in paths.items()}
            times = {name:[] for name in paths}
            for iteration in range(8):
                order = tuple(paths) if (iteration+job["block"])%2==0 else tuple(paths)[::-1]
                for name in order:
                    times[name].append(timed(mx,paths[name])[1])
            keep = np.asarray(paths["expanded"]())
            position = np.asarray(points).astype(np.float64)
            camera_z = np.asarray(pose).astype(np.float64)
            depth = (position*camera_z[:3]).sum(axis=1)+camera_z[3]
            if np.any(~keep & (depth>=near)):
                raise ValueError(f"Cluster traversal rejected a potentially visible center at camera {identity}")
            poses.append(dict(camera=identity, kept=int(keep.sum()), rejected=int((~keep).sum()),
                              first=first, times=times, binary64_boundary_safe=True,
                              checksum=hashlib.sha256(keep.tobytes()).hexdigest()))
        builds.append(dict(leaf=leaf,nodes=clusters.minimum.shape[0],bytes=clusters.bytes,
                           build_ms=build_ms,poses=poses,allocator=memory(mx)))
    return dict(population=points.shape[0],builds=builds), {
        f"{b['leaf']}/{p['camera']}":p["checksum"] for b in builds for p in b["poses"]
    }


def compaction(mx,np,job):
    rng = np.random.default_rng(job["seed"])
    kernel = scatter_kernel(mx)
    rows = []
    hashes = {}
    for n in MASK_SIZES:
        for fraction in FRACTIONS:
            raw = rng.random(n)<fraction
            mask = mx.array(raw)
            mx.eval(mask)
            selected = np.flatnonzero(raw).astype(np.int32)
            samples = []
            for repeat in range(6):
                start = perf_counter()
                indices, kept = compact(mx,kernel,mask)
                if indices is not None:
                    mx.eval(indices)
                samples.append((perf_counter()-start)*1000)
            result = np.arange(n,dtype=np.int32) if indices is None else np.asarray(indices)
            if kept != len(selected) or not np.array_equal(result,selected):
                raise ValueError(f"Stable compaction mismatch at size {n} density {fraction}")
            key = f"{n}/{fraction}"
            sha = hashlib.sha256(result.tobytes()).hexdigest()
            hashes[key] = sha
            rows.append(dict(size=n,fraction=fraction,kept=kept,first_ms=samples[0],
                             warm_median_ms=median(samples[1:]),samples_ms=samples,
                             all_visible_bypass=indices is None,checksum=sha,allocator=memory(mx)))
    return dict(cases=rows), hashes


def worker(args):
    require_inherited_lease()
    sys.path.insert(0,str(ROOT))
    import mlx.core as mx
    import numpy as np

    job = json.loads(args.worker)
    if job not in jobs(args.step) or hash_inventory(inventory()) != DEPENDENCIES:
        raise ValueError("Unexpected geometry workload or dependency inventory")
    mx.set_cache_limit(6*2**30)
    run = traversal if args.step=="187" else compaction
    outcomes, checksum = run(mx,np,job)
    write_report(args.out,dict(status="PASS",job=job,invariants=invariants(),runtime=metadata(),
        dependency_inventory_sha=DEPENDENCIES,output_checksums=checksum,results=outcomes,
        thermal=command(["pmset","-g","therm"])[1].strip(),gpu_ceiling=CEILING))
    return 0


def summarize(rows,phase):
    results = list(indexed(rows,jobs(phase)).values())
    if phase=="188":
        expected=[(n,f) for n in MASK_SIZES for f in FRACTIONS]
        for row in results:
            cases=row["results"]["cases"]
            if ([(c["size"],c["fraction"]) for c in cases]!=expected
                    or {f"{c['size']}/{c['fraction']}":c["checksum"] for c in cases}!=row["output_checksums"]):
                raise ValueError("Missing, duplicate or corrupted compaction fixture")
    else:
        specs=load_manifest()
        real_checksums={}
        for row in results:
            workload=row["job"]["workload"]
            evidence=row["results"]
            leaves=evidence["builds"]
            camera_ids=specs[workload]["trajectory"] if workload in specs else list(range(3))
            if tuple(leaf["leaf"] for leaf in leaves)!=LEAF_SIZES:
                raise ValueError("Unexpected cluster configurations")
            for leaf in leaves:
                poses=leaf["poses"]
                if ([p["camera"] for p in poses]!=camera_ids or
                        any(p["kept"]+p["rejected"]!=evidence["population"]
                            or not p["binary64_boundary_safe"] for p in poses)):
                    raise ValueError("Traversal identity or conservative bound failure")
            if workload in specs:
                expected=real_checksums.setdefault(workload,row["output_checksums"])
                if row["output_checksums"]!=expected:
                    raise ValueError("Reconstructed-scene masks differ across repeated jobs")
    return [dict(job=row["job"], results=row["results"]) for row in results]


if __name__=="__main__":
    # The shared parent forwards worker identity but no campaign-only flags.
    p = parser()
    p.add_argument("--step",choices=("187","188"))
    args = p.parse_args()
    if args.worker:
        args.step = "188" if json.loads(args.worker)["kind"]=="compaction" else "187"
        sys.exit(worker(args))
    if args.step is None:
        p.error("Choose --step 187 or --step 188")
    with patch.object(harness,"stable_gpu_gate",stable_gate), patch.object(harness,"verify",verify):
        sys.exit(launch(args,args.step,Path(__file__).name,jobs,summarize,(
            "phase166_scene_inputs.py","phase166_scene_manifest.json","phase187_spatial_clusters.py",
            "phase188_visibility_compaction.py","run_phase181_matched_capacity.py",
            "run_phase183_preflight_lifecycle.py","run_phase164_dense.py",
        )))
