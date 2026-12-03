"""Fresh process comparisons of the two frozen M4 performance regressions."""
import argparse
import gc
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
from phase147_evidence import indexed, parity
from qualification_common import ROOT, command, digest, invariants, inventory, metadata, write_report
from run_phase140_143 import parent
from run_phase154_policy_comparison import RELEASE, RELEASE_SHA

MODES = {
    "156": ("release", "host", "prior", "integrated"),
    "157": ("prior", "integrated", "reserve_off", "release_camera"),
}
ORDER = (0, 1, 3, 2)
CAMERAS = (3, 3, 4, 4, 5, 5, 3, 4)
TAGS = ("first",) + tuple(f"warm_{i}" for i in range(1, len(CAMERAS)))
FROZEN = {
    "mlx_gs/renderer/experimental_m4.py": "313ce51b43a0eb41bc50e4931d8ba1b7ce517f1372f3fea9b526c26e9f8bd7dd",
    "mlx_gs/renderer/mlx3d_cpp_compat.py": "2554ff81b3ae12a40a1b7cc07b6cb79769dc0c4036216cf3bf6e8e91ada6425e",
}


def jobs(phase):
    density, initial_seed = ("sparse", 12349) if phase == "156" else ("moderate", 12345)
    modes = MODES[phase]
    return [
        dict(kind="isolated", workload="fullhd", density=density, block=block,
             mode=modes[(offset + block) % len(modes)], seed=initial_seed + block)
        for block in range(4) for offset in ORDER
    ]


def summarize(rows, phase):
    results = indexed(rows, jobs(phase))
    matrix = []
    modes = MODES[phase]
    for block in range(4):
        workers = {row["job"]["mode"]: row for row in results.values() if row["job"]["block"] == block}
        reference = workers[modes[0]]
        frame_controls = {frame["tag"]: frame for frame in reference["frames"]}
        block_modes = {}
        for mode in modes:
            result = workers[mode]
            parity(reference["output_checksums"], result["output_checksums"], TAGS)
            first = result["frames"][0]["wall_ms"]
            warm = [frame["wall_ms"] for frame in result["frames"][1:]]
            block_modes[mode] = dict(
                first_ms=first, warm_ms=median(warm),
                first_delta=first - frame_controls["first"]["wall_ms"],
                warm_delta=median(frame["wall_ms"] - frame_controls[frame["tag"]]["wall_ms"]
                                  for frame in result["frames"][1:]),
                route=result["dispatch"], construct_ms=result["startup_ms"]["construction"],
                memory=result["memory"])
        matrix.append(dict(block=block, seed=reference["job"]["seed"], modes=block_modes))
    return matrix


def snapshot(mx):
    memory = dict(active=mx.get_active_memory(), peak=mx.get_peak_memory(),
                  cache=mx.get_cache_memory(), rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    if memory["active"] + memory["cache"] > 13 * 2**30:
        raise MemoryError("Worker exceeded 13 GiB allocator limit")
    return memory


def frozen_release():
    path = "mlx_gs/renderer/mlx3d_cpp_compat.py"
    rc, content, _ = command(["git", "show", f"{RELEASE}:{path}"])
    if rc or hashlib.sha256(content.encode()).hexdigest() != RELEASE_SHA:
        raise ValueError("Frozen release adapter digest differs")
    module = ModuleType("_phase156_release")
    module.__file__ = str(ROOT / path)
    exec(compile(content, module.__file__, "exec"), module.__dict__)
    module._MODULE_NAME = "mlx3d.splatting._phase156_release_fast"
    return module


def make_scene(mx, np, gaussians, seed, density):
    rng = np.random.default_rng(seed)
    n, extent, scale = (504000, 1.2, .61) if density == "sparse" else (700000, 1., 1.)
    return gaussians(
        means=mx.array(np.column_stack([rng.uniform(-1.8, 1.8, n)*extent,
                    rng.uniform(-1.2, 1.2, n)*extent, rng.uniform(2.5, 7, n)]).astype(np.float32)),
        scales=mx.array((rng.uniform(-3.9, -2.7, (n, 3))+np.log(scale)).astype(np.float32)),
        quaternions=mx.array(np.tile([1., 0., 0., 0.], (n, 1)).astype(np.float32)),
        opacities=mx.array(rng.uniform(-1., 1., (n, 1)).astype(np.float32)),
        sh_coeffs=mx.array(rng.uniform(-.5, .5, (n, 1, 3)).astype(np.float32)))


def worker(args):
    require_inherited_lease()
    begin = time.perf_counter()
    sys.path.insert(0, str(ROOT))
    import mlx.core as mx
    import numpy as np
    from contextlib import ExitStack
    from mlx_gs.core.gaussians import Gaussians
    from mlx_gs.renderer import mlx3d_cpp_compat as api
    from mlx_gs.renderer.experimental_m4 import ExperimentalM4Renderer
    from phase142_combined import CombinedRenderer
    from bench_phase49_breakdown import camera

    startup = {"imports": (time.perf_counter() - begin) * 1000}
    job = json.loads(args.worker)
    mode = job["mode"]
    mx.set_cache_limit(6 * 2**30)
    _, thermal_start, _ = command(["pmset", "-g", "therm"])
    memory = {"before_scene": snapshot(mx)}
    tick = time.perf_counter()
    scene = make_scene(mx, np, Gaussians, job["seed"], job["density"])
    startup["scene"] = (time.perf_counter() - tick) * 1000
    memory["scene"] = snapshot(mx)
    tick = time.perf_counter()
    release = frozen_release() if mode in ("release", "release_camera") else None
    startup["release_source"] = (time.perf_counter() - tick) * 1000
    tick = time.perf_counter()
    if mode == "release":
        renderer = release.PersistentCppCompatRenderer(scene)
    elif mode == "host":
        renderer = api.PersistentCppCompatRenderer(scene)
    elif mode == "prior":
        renderer = CombinedRenderer(scene, supported_device=True)
    else:
        renderer = ExperimentalM4Renderer(scene, supported_device=True, reserve_reset=mode != "reserve_off")
    startup["construction"] = (time.perf_counter() - tick) * 1000
    memory["constructed"] = snapshot(mx)
    api_for_camera = release if mode in ("release", "release_camera") else api
    frames = []
    checksums = {}
    native = renderer._renderer
    render_prepared = getattr(renderer, "_render_prepared", None)

    def render(cam):
        tick = time.perf_counter()
        prepared = api_for_camera._camera(cam)
        bg = api_for_camera._background(None)
        prepared_at = time.perf_counter()
        if render_prepared is None:
            output = native.render(prepared, background=bg)["image"]
        else:
            output = render_prepared(prepared, bg)
        submitted = time.perf_counter()
        mx.eval(output)
        elapsed = (time.perf_counter() - tick) * 1000
        values = np.asarray(output)
        if values.shape != (1080, 1920, 3) or values.dtype != np.float32 or not np.isfinite(values).all():
            raise ValueError("Invalid RGB output")
        sha = hashlib.sha256(np.ascontiguousarray(values)).hexdigest()
        return elapsed, (prepared_at-tick)*1000, (submitted-prepared_at)*1000, sha

    for i, (tag, index) in enumerate(zip(TAGS, CAMERAS)):
        cam = camera(1920, 1080, index)
        if i >= 3 and i % 2:
            cam.W2C = cam.W2C + mx.zeros((4, 4), stream=mx.gpu)
        elapsed, camera_ms, call_ms, sha = render(cam)
        checksums[tag] = sha
        frames.append(dict(tag=tag, rgb=sha, wall_ms=elapsed, camera_ms=camera_ms,
                           native_submit_ms=call_ms, counts=dict(native.last_frame_counts),
                           reserve=native._capacity, memory=snapshot(mx)))

    routes = []
    stages = {}
    module = None
    for native_type in type(native).__mro__:
        candidate_module = sys.modules.get(native_type.__module__)
        if candidate_module is not None and hasattr(candidate_module, "_radix_tile_argsort"):
            module = candidate_module
            break
    if module is None or not hasattr(module, "_radix_tile_argsort"):
        raise RuntimeError("Could not find native sort module")

    def trace(fn, name):
        def invoke(*a, **kw):
            if name in ("radix", "selective"):
                routes.append(dict(route=name, slots=int(a[0].size), tiles=int(a[1]), group=kw.get("scatter_group")))
                tick = time.perf_counter()
                mx.eval(a[0])
                stages["mask_and_keys"] = (time.perf_counter()-tick)*1000
            tick = time.perf_counter()
            result = fn(*a, **kw)
            if result is not None:
                mx.eval(result)
            stages[name] = (time.perf_counter()-tick)*1000
            return result
        return invoke

    with ExitStack() as stack:
        for attr, name in (("_radix_tile_argsort", "radix"), ("_selective_final3_argsort", "selective"),
                           ("_cpp_compat_geometry_kernel", "geometry")):
            stack.enter_context(patch.object(module, attr, trace(getattr(module, attr), name)))
        _, _, _, verified = render(camera(1920, 1080, 3))
    if verified != checksums["first"]:
        raise ValueError("Instrumented RGB differs from same uninstrumented camera")
    if not routes or routes[-1]["slots"] != native.last_frame_counts["sorted"]:
        raise ValueError(f"Unexpected sort trace: {routes}")
    if job["density"] == "sparse" and routes[-1]["route"] != "radix":
        raise ValueError("Sparse fixture did not exercise radix fallback")
    memory["warmed"] = snapshot(mx)
    del native, renderer, scene, render_prepared
    gc.collect()
    memory["collected"] = snapshot(mx)
    _, thermal_end, _ = command(["pmset", "-g", "therm"])
    write_report(args.out, dict(status="PASS", job=job, invariants=invariants(),
        dependency_inventory_sha=hash_inventory(inventory()), output_checksums=checksums, frames=frames,
        dispatch=routes, stage_probe_ms=stages, startup_ms=startup, memory=memory,
        thermal=dict(before=thermal_start.strip(), after=thermal_end.strip()), runtime=metadata()))
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=MODES, default="156")
    parser.add_argument("--attest-m4", action="store_true")
    parser.add_argument("--worker")
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--resume-from", type=Path)
    parser.add_argument("--stop-after", type=int)
    args = parser.parse_args()
    if args.worker:
        return worker(args)
    if not args.attest_m4 or platform.system() != "Darwin" or platform.machine() != "arm64":
        parser.error("M4 attestation required")
    for path, sha in FROZEN.items():
        if digest(ROOT / path) != sha:
            parser.error(f"Frozen comparison source differs: {path}")
    return parent(args, worker_script=Path(__file__).name, job_factory=jobs, summary_factory=summarize,
                  extra_sources=("phase147_evidence.py", "phase142_combined.py",
                                 "run_phase154_policy_comparison.py", "../../../../mlx_gs/renderer/experimental_m4.py"))


if __name__ == "__main__":
    sys.exit(main())
