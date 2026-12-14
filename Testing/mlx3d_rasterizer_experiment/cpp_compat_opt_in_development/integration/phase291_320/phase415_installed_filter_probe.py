"""Observe installed fixed filter and subgroup tile calls without evaluating tensors."""

import atexit
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import subprocess
import shlex
import sys
import sysconfig


HOST_STEPS = (120, 140, 160, 180, 200, 220, 240, 241)


TRIANGLE_WORKERS = {
    "benchmark.py", "train_run.py", "evaluate.py", "monitor.py", "pipeline.py", "heldout_benchmark.py",
    "check_simd_candidate.py", "compare_timing.py", "run_runtime.py",
}


def host_guard():
    def sample(*args):
        try:
            return subprocess.check_output(args, text=True, timeout=10, stderr=subprocess.STDOUT).strip()
        except (OSError, subprocess.SubprocessError) as exc:
            raise RuntimeError("Host resource probe unavailable") from exc

    table = sample("/bin/ps", "-axo", "pid=,ppid=,command=")
    if not table:
        raise RuntimeError("Process inventory unavailable")
    rows = [line.split(maxsplit=2) for line in table.splitlines()]
    processes = {int(pid): (int(parent), command) for row in rows if len(row) == 3
                 for pid, parent, command in [row] if pid.isdigit() and parent.isdigit()}
    if os.getpid() not in processes:
        raise RuntimeError("Process inventory incomplete")
    ancestors = set()
    pid = os.getpid()
    while pid in processes and pid not in ancestors:
        ancestors.add(pid)
        pid = processes[pid][0]
    for pid, (_, command) in processes.items():
        if pid in ancestors:
            continue
        try:
            args = shlex.split(command)
        except ValueError:
            args = command.split()
        if not args or not ("python" in Path(args[0]).name.lower() or Path(args[0]).name == "conda"):
            continue
        script = next((Path(arg).name for arg in args[1:] if arg.endswith(".py")), None)
        triangle = "/envs/triangle_splatting/bin/python" in args[0] and script in TRIANGLE_WORKERS
        if (script == "profile_tilelist.py" or triangle or
                any(re.fullmatch(r"((run|bench|test)_phase\d+.*|run_overnight_renderer|"
                                 r"run_renderer_qualification|run_cpp_compat_api_integrity_gate|test_runtime_adapter|"
                                 r"test_persistent_cpp_compat_api|train_mlx|train_torch|benchmark_mlx_vs_torch)\.py",
                                 Path(arg).name) for arg in args[1:])):
            raise RuntimeError("Concurrent legacy project worker")
    thermal = sample("/usr/bin/pmset", "-g", "therm")
    if thermal.splitlines() != ["Note: No thermal warning level has been recorded",
                                "Note: No performance warning level has been recorded",
                                "Note: No CPU power status has been recorded"]:
        raise RuntimeError(f"Thermal or power state requires review: {thermal}")
    free = re.search(r"System-wide memory free percentage:\s*(\d+)%", sample("/usr/bin/memory_pressure", "-Q"))
    if not free or not 20 <= int(free[1]) <= 100:
        raise RuntimeError("Free memory unavailable or below 20%")
    return dict(thermal=thermal, free_memory_pct=int(free[1]))


def install(record, site):
    entry = str(site / "mlx_gs/prepared_train_subgroup_tiles.py")
    payload = str(site / "mlx_gs/training/fixed_filter_experimental.py")
    backward = str(site / "mlx_gs/training/deterministic_shape.py")
    compact = str(site / "mlx_gs/prepared_train_compact_loss.py")
    state = dict(pid=os.getpid(), verified_shaders=[], provisions=0, backward_interactions=[],
                 allocator=[], host=[], mismatched_consumers=0, filter_sources=[], filter_axes=[], fixed_calls=0)
    kernel = horizontal = vertical = None

    def observe(frame, event, value):
        nonlocal kernel, horizontal, vertical
        if event != "return" or value is None:
            return
        code = frame.f_code
        if code.co_name in ("shader", "apply_axis", "fixed") and os.path.realpath(code.co_filename) == payload:
            if code.co_name == "shader" and frame.f_back.f_code.co_name == "kernel":
                state["filter_sources"].append([frame.f_locals["axis"], sha256(value.encode()).hexdigest()])
            elif code.co_name == "apply_axis":
                axis = frame.f_locals["axis"]
                inputs = frame.f_locals["values"]
                if tuple(value.shape) != (5, 256, 384, 3) or value.dtype != sys.modules["mlx.core"].float32:
                    raise RuntimeError("Unexpected fixed filter output")
                if axis == "horizontal" and horizontal is None and vertical is None:
                    horizontal = value
                elif axis == "vertical" and inputs is horizontal and horizontal is not None:
                    vertical = value
                else:
                    raise RuntimeError("Unexpected filter order or horizontal consumer")
                state["filter_axes"].append(axis)
            elif code.co_name == "fixed":
                if vertical is not value:
                    raise RuntimeError("Unexpected vertical consumer")
                horizontal = vertical = None
                state["fixed_calls"] += 1
        elif code.co_name == "verified_shader" and os.path.realpath(code.co_filename) == entry:
            state["verified_shaders"].append([sha256(text.encode()).hexdigest() for text in value])
        elif code.co_name == "subgroup_kernels" and os.path.realpath(code.co_filename) == entry:
            kernel = value[1]
            state["provisions"] += 1
        elif code.co_name == "_backward" and os.path.realpath(code.co_filename) == backward:
            locals_ = frame.f_locals
            interactions = locals_["total"]
            if (kernel is None or locals_["tiles_kernel"] is not kernel or
                    locals_["partials"].shape != (interactions, 17)):
                state["mismatched_consumers"] += 1
            state["backward_interactions"].append(interactions)
        elif code.co_name == "step" and os.path.realpath(code.co_filename) == compact:
            step = frame.f_locals["self"].steps
            if state["fixed_calls"] != step - 117:
                raise RuntimeError("Unexpected filter count for installed Room step")
            mx = sys.modules["mlx.core"]
            sample = dict(step=step, active=mx.get_active_memory(), cache=mx.get_cache_memory(),
                          peak=mx.get_peak_memory())
            state["allocator"].append(sample)
            if sample["active"] + sample["cache"] > 13 * 2**30:
                raise MemoryError("Observed active plus cache exceeded 13 GiB")
            if step in HOST_STEPS:
                state["host"].append(dict(step=step, **host_guard()))

    def write():
        sys.setprofile(None)
        with record.open("x") as stream:
            json.dump(state, stream, sort_keys=True, allow_nan=False)
            stream.write("\n")

    sys.setprofile(observe)
    atexit.register(write)


if origin := os.environ.get("PHASE344_ORIGIN_RECORD"):
    path = Path(origin)
    suffix = ".origin.json"
    if path.name.startswith("real_installed-fixed-filter_") and path.name.endswith("_installed-resume" + suffix):
        install(path.with_name(path.name.removesuffix(suffix) + ".tiles.json"),
                Path(sysconfig.get_paths()["purelib"]).resolve())
