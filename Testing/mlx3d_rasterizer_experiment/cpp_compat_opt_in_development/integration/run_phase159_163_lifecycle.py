"""Mode-isolated startup, persistent memory, and renderer transition qualification."""
import argparse
from collections import defaultdict
from contextlib import ExitStack
import gc
import hashlib
import json
from pathlib import Path
import platform
from statistics import median
import sys
import time
from unittest.mock import patch

from phase138_checkpoint import hash_inventory
from phase140_gpu_lease import require_inherited_lease
from phase147_evidence import indexed, parity
from qualification_common import ROOT, command, digest, invariants, inventory, metadata, write_report
from run_phase140_143 import parent
from run_phase156_157_isolated import FROZEN, frozen_release, make_scene, snapshot

MODES = ("release", "integrated", "rank8")

def jobs(_):
    orders = (MODES, MODES[1:]+MODES[:1], MODES[2:]+MODES[:2], MODES[::-1])
    return [dict(kind="contracts",workload="api",density="matrix",block=0,seed=0,mode="rank8")] + [
        dict(kind="persistent", workload="lifecycle", density="matrix", block=block,
             seed=19141+block, mode=mode)
        for block,order in enumerate(orders) for mode in order]


def summarize(rows, phase):
    results = indexed(rows, jobs(phase))
    contracts = next(r for r in results.values() if r["job"]["kind"] == "contracts")
    if len(contracts["contracts"]["checks"]) != 65 or len(contracts["boundaries"]) != 10:
        raise ValueError("Incomplete candidate API or boundary checks")
    matrix = []
    for block in range(4):
        a, b, c = (next(row for row in results.values() if row["job"]["block"] == block
                       and row["job"]["kind"] == "persistent" and row["job"]["mode"] == mode)
                   for mode in MODES)
        for alternative in (b,c):
            parity(a["output_checksums"],alternative["output_checksums"],tuple(a["output_checksums"]))
        phases = defaultdict(list)
        for release, baseline, candidate in zip(a["frames"], b["frames"], c["frames"]):
            if any(release["tag"] != r["tag"] or release["camera"] != r["camera"] for r in (baseline,candidate)):
                raise ValueError("Mismatched frame order or camera")
            phases[release["segment"]].append((release["wall_ms"], baseline["wall_ms"],candidate["wall_ms"]))
        matrix.append(dict(block=block, seed=a["job"]["seed"], frames=len(a["frames"]),
            segments={name:dict(release_ms=median(x for x,_,_ in vals),
                                integrated_ms=median(y for _,y,_ in vals),
                                paired_ms=median(y-x for x,y,_ in vals),
                                rank8_ms=median(z for _,_,z in vals),
                                rank8_vs_integrated_ms=median(z-y for _,y,z in vals),
                                rank8_vs_release_ms=median(z-x for x,_,z in vals)) for name,vals in phases.items()},
            startup={r["job"]["mode"]:r["startup"] for r in (a,b,c)},
            memory={r["job"]["mode"]:r["memory"] for r in (a,b,c)}))
    return matrix


def contract_worker(args, job, mx, np, camera, scene, api, candidate_class, native_module):
    from functools import partial
    from phase159_rank8_candidate import SNAPSHOT_SHA
    from run_phase124_api_contract import worker as api_contracts
    reference = args.out.with_name("phase163_contract_reference.py")
    rc, code, _ = command(["git","show","6487258:mlx_gs/renderer/mlx3d_cpp_compat.py"])
    if rc:
        raise RuntimeError("Cannot recover frozen contract reference")
    with reference.open("x") as stream:
        stream.write(code)
    report = args.out.with_name("phase163_api_contract_detail.json")
    create = partial(candidate_class,supported_device=True)

    def one_shot(gaussians, view, background=None, **options):
        encoded_view, encoded_bg = api._camera(view), api._background(background)
        return create(gaussians,**options)._render_prepared(encoded_view,encoded_bg)

    with patch.object(api,"PersistentCppCompatRenderer",create), patch.object(api,"render_cpp_compat",one_shot):
        if not api_contracts(report,reference):
            raise RuntimeError("Candidate API contracts failed")
    contracts = json.loads(report.read_text())
    inputs = scene(96)
    candidate = create(inputs)
    baseline = api.PersistentCppCompatRenderer(inputs)
    cases = (
        (1920,1080,31_999_999,"radix4"),
        (1920,1080,32_000_000,"final3"),
        (1920,1080,34_000_000,"final3"),
        (1920,1080,34_000_001,"radix4"),
        (2560,1440,32_000_000,"radix4"),
        (2560,1440,52_999_999,"radix4"),
        (2560,1440,53_000_000,"rank8"),
        (2560,1440,56_000_000,"rank8"),
        (2560,1440,56_000_001,"radix4"),
        (2559,1440,54_000_000,"radix4"),
    )
    checksums, boundaries = {}, []
    for width,height,slots,expected in cases:
        candidate._renderer._capacity = baseline._renderer._capacity = slots
        calls = []
        with ExitStack() as stack:
            trace_sorters(native_module, stack, calls)
            view = camera(width,height,3)
            actual, gold = candidate.render(view),baseline.render(view)
            mx.eval(actual,gold)
        actual, gold = np.asarray(actual),np.asarray(gold)
        if not np.array_equal(actual.view(np.uint32),gold.view(np.uint32)):
            raise ValueError("Candidate boundary RGB differs")
        if len(calls) != 1 or calls[0]["route"] != expected or calls[0]["slots"] != slots:
            raise ValueError(f"Candidate boundary dispatch differs: {calls}, {expected}")
        key=f"{width}x{height}_{slots}"
        checksums[key]=hashlib.sha256(actual.tobytes()).hexdigest()
        boundaries.append(dict(label=key,dispatch=calls[0]))
    write_report(args.out,dict(status="PASS",job=job,invariants=invariants(),runtime=metadata(),
        dependency_inventory_sha=hash_inventory(inventory()),output_checksums=checksums,
        contracts=contracts,boundaries=boundaries,candidate_native_sha256=SNAPSHOT_SHA))
    return 0


def trace_sorters(module, stack, routes):
    def wrap(fn, label):
        def trace(keys, tiles, **kwargs):
            effective = "rank8" if kwargs.get("rank8") else label
            routes.append(dict(route=effective, slots=int(keys.size), tiles=int(tiles),
                               scatter_group=kwargs.get("scatter_group")))
            return fn(keys,tiles,**kwargs)
        return trace
    for attr,label in (("_radix_tile_argsort","radix4"),("_selective_final3_argsort","final3")):
        stack.enter_context(patch.object(module,attr,wrap(getattr(module,attr),label)))


def worker(args):
    require_inherited_lease()
    started = time.perf_counter()
    sys.path.insert(0, str(ROOT))
    import mlx.core as mx
    import numpy as np
    from mlx_gs.core.gaussians import Gaussians
    from mlx_gs.renderer import mlx3d_cpp_compat as api
    from mlx_gs.renderer.experimental_m4 import ExperimentalM4Renderer
    from bench_phase49_breakdown import camera, scene
    from phase159_rank8_candidate import Rank8M4Renderer, SNAPSHOT_SHA, native_class as rank8_class

    startup = {"imports_ms": (time.perf_counter()-started)*1000}
    job = json.loads(args.worker)
    mx.set_cache_limit(6*2**30)
    if job["kind"] == "contracts":
        native_module = sys.modules[rank8_class().__mro__[1].__module__]
        return contract_worker(args,job,mx,np,camera,scene,api,Rank8M4Renderer,native_module)
    _, thermal_before, _ = command(["pmset", "-g", "therm"])
    memory = {"initial": snapshot(mx)}
    tick = time.perf_counter()
    release = frozen_release() if job["mode"] == "release" else None
    startup["reference_ms"] = (time.perf_counter()-tick)*1000
    tick = time.perf_counter()
    small = scene(1024)
    medium = make_scene(mx,np,Gaussians,job["seed"],"moderate")
    sparse = make_scene(mx,np,Gaussians,job["seed"]+17,"sparse")
    dense = Gaussians(means=medium.means*mx.array([.78,.78,1.]),
                      scales=medium.scales+np.log(1.14), quaternions=medium.quaternions,
                      opacities=medium.opacities, sh_coeffs=medium.sh_coeffs)
    mx.eval(dense.means,dense.scales)
    startup["scene_preparation_ms"] = (time.perf_counter()-tick)*1000
    memory["scene_resident"] = snapshot(mx)
    tick = time.perf_counter()
    native_class = rank8_class() if job["mode"] == "rank8" else (release or api)._renderer_class()
    startup["verified_load_ms"] = (time.perf_counter()-tick)*1000
    native_module = sys.modules[(native_class.__mro__[1] if job["mode"] == "rank8" else native_class).__module__]
    tick = time.perf_counter()
    if release:
        current = release.PersistentCppCompatRenderer(small)
    else:
        factory = Rank8M4Renderer if job["mode"] == "rank8" else ExperimentalM4Renderer
        current = factory(small,supported_device=True)
    startup["construction_ms"] = (time.perf_counter()-tick)*1000
    memory["constructed"] = snapshot(mx)
    frames = []
    checksums = {}

    def frame(tag,segment,w,h,i,record=True):
        cam = camera(w,h,i)
        if i%2 == 0:
            cam.W2C = cam.W2C + mx.zeros((4,4),stream=mx.gpu)
        before = current._renderer._capacity
        tick = time.perf_counter()
        image = current.render(cam)
        submitted = time.perf_counter()
        mx.eval(image)
        complete = time.perf_counter()
        values = np.asarray(image)
        if values.shape != (h,w,3) or values.dtype != np.float32 or not np.isfinite(values).all():
            raise ValueError(f"Invalid RGB frame {tag}")
        rgb = hashlib.sha256(np.ascontiguousarray(values)).hexdigest()
        if record:
            if tag in checksums:
                raise ValueError(f"Duplicate frame {tag}")
            checksums[tag] = rgb
            frames.append(dict(tag=tag, segment=segment, camera=[w,h,i], rgb=rgb,
                wall_ms=(complete-tick)*1000, submit_ms=(submitted-tick)*1000,
                counts=dict(current._renderer.last_frame_counts), reserve_before=before,
                reserve_after=current._renderer._capacity, memory=snapshot(mx),
                reserve_reset=getattr(current,"last_reserve_reset",None)))
        return rgb

    frame("startup","startup",640,360,3)
    startup["first_use_ms"] = (startup["verified_load_ms"] + startup["construction_ms"]
                               + frames[-1]["wall_ms"])
    memory["first_frame"] = snapshot(mx)
    for i in range(12):
        frame(f"continuous_small_{i}","continuous_small",640,360,3+i//4)

    route_probes = {}
    for density, data in (("sparse",sparse),("moderate",medium),("dense",dense)):
        current.update(data)
        for size,w,h,count in (("fullhd",1920,1080,7),("highres",2560,1440,5)):
            segment = f"{size}_{density}"
            for i in range(count):
                frame(f"{segment}_{i}",segment if i else f"{segment}_first",w,h,3+i//2)
            routes = []
            with ExitStack() as stack:
                trace_sorters(native_module,stack,routes)
                rgb = frame("probe",segment,w,h,3,record=False)
            if rgb != checksums[f"{segment}_0"]:
                raise ValueError(f"Actual-route probe changed pixels for {segment}")
            route_probes[segment] = routes or [{"route":"mlx"}]
            memory[segment] = snapshot(mx)

    # Repeat a bounded replacement sequence and change camera resolution without replacement.
    transition_counts = (4097,4096,3072,2048,1024,1024,4096,1024)
    for i,count in enumerate(transition_counts):
        if i >= 4 or i == 0:
            current.update(medium)
            frame(f"large_{i}","large_restore",1920,1080,3)
        current.update(small if count == 1024 else scene(count))
        if i == 3:
            current.update(scene(4096))
            current.update(scene(count))
        frame(f"small_first_{i}","small_transition",640,360,3)
        frame(f"small_repeat_{i}","small_transition_repeat",640,360,3)
        frame(f"resolution_{i}","resolution_change",641,360,4)
        if i == 5:
            time.sleep(1)
    memory["after_transitions"] = snapshot(mx)
    del current, small, sparse, medium, dense
    memory["released"] = snapshot(mx)
    gc.collect()
    memory["collected"] = snapshot(mx)
    _, thermal_after, _ = command(["pmset", "-g", "therm"])
    write_report(args.out, dict(status="PASS", job=job, invariants=invariants(), runtime=metadata(),
        dependency_inventory_sha=hash_inventory(inventory()), output_checksums=checksums, frames=frames,
        startup=startup, memory=memory, dispatch=route_probes,
        candidate_native_sha256=SNAPSHOT_SHA if job["mode"] == "rank8" else None,
        thermal={"before":thermal_before.strip(),"after":thermal_after.strip()}))
    return 0


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--attest-m4",action="store_true")
    parser.add_argument("--worker")
    parser.add_argument("--reference",type=Path)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--resume-from",type=Path)
    parser.add_argument("--stop-after",type=int)
    args=parser.parse_args()
    if args.worker:
        return worker(args)
    if not args.attest_m4 or platform.system() != "Darwin" or platform.machine() != "arm64":
        parser.error("M4 attestation required")
    for path,sha in FROZEN.items():
        if digest(ROOT/path) != sha:
            parser.error(f"Frozen comparison source differs: {path}")
    args.phase="163"
    return parent(args,worker_script=Path(__file__).name,job_factory=jobs,summary_factory=summarize,
        extra_sources=("phase147_evidence.py","phase142_combined.py","run_phase154_policy_comparison.py",
                       "run_phase156_157_isolated.py","phase159_rank8_candidate.py",
                       "../../../../mlx_gs/renderer/experimental_m4.py"))


if __name__ == "__main__":
    sys.exit(main())
