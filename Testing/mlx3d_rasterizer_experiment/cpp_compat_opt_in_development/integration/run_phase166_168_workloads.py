"""Real-scene parity, bounded sustained sessions, and progressive population scaling."""
from contextlib import ExitStack
import json
from pathlib import Path
from statistics import median, quantiles
import sys
import time

from phase138_checkpoint import hash_inventory
from phase140_gpu_lease import require_inherited_lease
from phase147_evidence import indexed, parity
from phase166_scene_inputs import MANIFEST, load_manifest, read_scene, view
from qualification_common import ROOT, command, digest, invariants, inventory, memory_pressure_gate, metadata, write_report
from run_phase164_dense import MODES, launch, memory, parser, release_api, render_frame, scene, trace

RESOLUTIONS=((640,360),(1280,720),(1920,1080),(2560,1440))
SCALE=(
    (100000,640,360,0.),
    (500000,1920,1080,0.),
    (700000,2560,1440,0.),
    (1000000,2560,1440,-.30),
    (2000000,1920,1080,-.85),
)


def jobs(phase):
    result=[]
    if phase=="166":
        for block in range(2):
            for name in load_manifest():
                for mode in MODES[::1 if block==0 else -1]:
                    result.append(dict(kind="real",workload=name,density="reconstruction",
                        block=block,mode=mode,seed=block,assets=digest(MANIFEST)))
    elif phase=="167":
        result=[dict(kind="soak",workload="bonsai_fern",density="real",block=0,mode="phase155",
                     seed=0,assets=digest(MANIFEST),seconds=180)]
    else:
        for block,(n,w,h,scale) in enumerate(SCALE):
            for mode in MODES[::1 if block%2==0 else -1]:
                result.append(dict(kind="scale",workload=f"{n}_{w}x{h}",density="synthetic",
                    block=block,mode=mode,seed=41701,n=n,w=w,h=h,log_scale_shift=scale))
    return result


def paired(a,b):
    tags=[f["tag"] for f in a["frames"]]
    parity(a["output_checksums"],b["output_checksums"],tags)
    segments=sorted({f["segment"] for f in a["frames"]})
    rows=[]
    for segment in segments:
        left=[f["wall_ms"] for f in a["frames"] if f["segment"]==segment]
        right=[f["wall_ms"] for f in b["frames"] if f["segment"]==segment]
        rows.append(dict(segment=segment,first=[left[0],right[0]],
            warm=[median(left[1:]),median(right[1:])],
            p95=[quantiles(x[1:],n=20,method="inclusive")[-1] for x in (left,right)],
            paired=median(y-x for x,y in zip(left[1:],right[1:]))))
    return dict(workload=a["job"]["workload"],block=a["job"]["block"],segments=rows,
                frame_pairs=len(tags))


def summarize(rows,phase):
    results=list(indexed(rows,jobs(phase)).values())
    if phase=="167":
        return [dict(completed=r["completed"],seconds=r["seconds"],samples=r["samples"],
                     frame_count=r["frame_count"],reason=r["stop_reason"]) for r in results]
    return [paired(a,next(b for b in results if b["job"]["mode"]=="phase155"
                       and a["job"]["block"]==b["job"]["block"] and a["job"]["workload"]==b["job"]["workload"]))
            for a in results if a["job"]["mode"]=="release"]


def sorter_module(engine):
    return next(sys.modules[c.__module__] for c in type(engine._renderer).__mro__
                if hasattr(sys.modules.get(c.__module__),"_radix_tile_argsort"))


def route_probe(mx,np,engine,camera,rgb):
    routes=[]
    with ExitStack() as stack:
        trace(sorter_module(engine),stack,routes)
        image=render_frame(mx,np,engine,camera,"route_probe")
    if image["rgb"]!=rgb:
        raise ValueError("Dispatch probe changed pixels")
    return routes or [{"route":"mlx","slots":image["counts"].get("sorted")}]


def measured_series(mx,np,engine,cameras,label):
    frames=[dict(render_frame(mx,np,engine,cam,f"{label}_{i}"),segment=label)
            for i,cam in enumerate(cameras)]
    return frames,route_probe(mx,np,engine,cameras[0],frames[0]["rgb"])


def soak(args,mx,np,factory):
    manifest=load_manifest()
    data,poses={},{}
    for name in ("bonsai","fern"):
        data[name],poses[name]=read_scene(manifest[name],mx,np)
    engine=factory(data["bonsai"])
    current="bonsai"
    hashes={}
    samples=[]
    total=0
    start=time.monotonic()
    stop=None
    for segment in ("continuous","resolutions","replacements"):
        segment_start=time.monotonic()
        previous_tick=segment_start
        latencies=[]
        frame_times=[]
        phase_count=0
        if segment=="replacements":
            time.sleep(2)
        checkpoint_path=args.out.with_name(args.out.stem+"_"+segment+".partial.json")
        while time.monotonic()-segment_start<60:
            planned="fern" if segment=="replacements" and (phase_count//18)%2 else "bonsai"
            if planned!=current:
                engine.update(data[planned])
                current=planned
            w,h=((1920,1080) if segment=="continuous" else RESOLUTIONS[(phase_count//8)%4])
            pose=(phase_count//3)%5
            key=f"{current}_{w}x{h}_{pose}"
            cam=view(poses[current][pose],manifest[current],w,h,mx,np)
            checked=key not in hashes or total%11==0
            frame=render_frame(mx,np,engine,cam,key,hash_rgb=checked)
            if checked:
                if key in hashes and hashes[key]!=frame["rgb"]:
                    raise ValueError(f"Sustained repeated frame changed pixels: {key}")
                hashes[key]=frame["rgb"]
            latencies.append(frame["wall_ms"])
            frame_times.append(frame["wall_ms"])
            phase_count+=1
            total+=1
            tick=time.monotonic()
            if tick-previous_tick>=15:
                remaining=None
                try:
                    remaining=memory_pressure_gate()
                except RuntimeError as exc:
                    stop=str(exc)
                thermal=command(["pmset","-g","therm"])[1].strip()
                if any("thermal warning level" in line.lower() and not line.startswith("Note:")
                       and any(token in line.lower() for token in ("serious","critical","severe"))
                       for line in thermal.splitlines()):
                    stop="Serious thermal warning"
                samples.append(dict(segment=segment,elapsed_s=tick-start,frames=total,
                    median_ms=median(latencies),p95_ms=quantiles(latencies,n=20,method="inclusive")[-1]
                    if len(latencies)>1 else latencies[0],memory=frame["memory"],free_pct=remaining,
                    thermal=thermal,reserve=frame["after"],counts=frame["counts"]))
                previous_tick=tick
                latencies.clear()
                if stop:
                    break
        with checkpoint_path.open("x") as stream:
            json.dump(dict(segment=segment,frames=phase_count,elapsed_s=time.monotonic()-segment_start,
                           samples=[r for r in samples if r["segment"]==segment],
                           frame_ms=frame_times,
                           complete=stop is None,stop=stop),stream,indent=2)
        if stop:
            break
    return dict(completed=stop is None,stop_reason=stop,seconds=time.monotonic()-start,
                frame_count=total,output_checksums=hashes,samples=samples)


def worker(args):
    require_inherited_lease()
    sys.path.insert(0,str(ROOT))
    import mlx.core as mx
    import numpy as np
    from bench_phase49_breakdown import camera
    from mlx_gs.core.gaussians import Gaussians
    from mlx_gs.renderer.experimental_m4 import ExperimentalM4Renderer

    job=json.loads(args.worker)
    mx.set_cache_limit(6*2**30)
    if job["mode"]=="release":
        factory=release_api().PersistentCppCompatRenderer
    else:
        def factory(data):
            return ExperimentalM4Renderer(data,supported_device=True)
    tick=time.perf_counter()
    if job["kind"]=="real":
        manifest=load_manifest()[job["workload"]]
        data,poses=read_scene(manifest,mx,np)
        shapes=RESOLUTIONS
        source=manifest
    elif job["kind"]=="scale":
        original=scene(mx,np,Gaussians,job["seed"],job["n"])
        data=Gaussians(means=original.means,scales=original.scales+job["log_scale_shift"],
                      quaternions=original.quaternions,opacities=original.opacities,sh_coeffs=original.sh_coeffs)
        shapes=((job["w"],job["h"]),)
        source={"gaussians":job["n"],"log_scale_shift":job["log_scale_shift"]}
    if job["kind"]=="soak":
        measurements=soak(args,mx,np,factory)
    else:
        load_ms=(time.perf_counter()-tick)*1000
        tick=time.perf_counter()
        engine=factory(data)
        setup_ms=(time.perf_counter()-tick)*1000
        all_frames=[]
        dispatch={}
        for w,h in shapes:
            label=f"{w}x{h}"
            if job["kind"]=="real":
                take=poses if job["block"]==0 else poses[::-1]
                cameras=[view(p,manifest,w,h,mx,np) for p in (take[0],*take,take[0])]
            else:
                cameras=[camera(w,h,i) for i in (3,3,4,4,5,3)]
            frames,routes=measured_series(mx,np,engine,cameras,label)
            if job["kind"]=="real":
                import hashlib
                blank=hashlib.sha256(bytes(w*h*3*4)).hexdigest()
                if any(f["rgb"]==blank for f in frames):
                    raise ValueError("Calibrated real-scene view rendered an empty black frame")
            all_frames.extend(frames)
            dispatch[label]=routes
        if max(f["counts"].get("sorted") or 0 for f in all_frames)>=2**31:
            raise OverflowError("Sorted slot count is outside the validated index width")
        measurements=dict(frames=all_frames,dispatch=dispatch,load_ms=load_ms,construct_ms=setup_ms,
            asset=source,output_checksums={f["tag"]:f["rgb"] for f in all_frames},
            thermal=command(["pmset","-g","therm"])[1].strip())
    write_report(args.out,dict(status="PASS",job=job,invariants=invariants(),runtime=metadata(),
        dependency_inventory_sha=hash_inventory(inventory()),**measurements))
    return 0


if __name__=="__main__":
    p=parser()
    p.add_argument("--phase",choices=("166","167","168"),default="166")
    args=p.parse_args()
    sources=("run_phase164_dense.py","phase166_scene_inputs.py","phase166_scene_manifest.json")
    sys.exit(worker(args) if args.worker else launch(args,args.phase,Path(__file__).name,jobs,summarize,sources))
