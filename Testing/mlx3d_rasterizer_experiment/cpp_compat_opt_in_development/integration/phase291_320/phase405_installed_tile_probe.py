"""Observe the installed tile factory and its actual training consumers."""

import atexit
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import sysconfig


HOST_STEPS = (120, 140, 160, 180, 200, 220, 240, 241)


def host_guard():
    def sample(*args):
        try:
            return subprocess.check_output(args, text=True, timeout=10, stderr=subprocess.STDOUT).strip()
        except (OSError, subprocess.SubprocessError) as exc:
            raise RuntimeError("Host resource probe unavailable") from exc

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
    backward = str(site / "mlx_gs/training/deterministic_shape.py")
    compact = str(site / "mlx_gs/prepared_train_compact_loss.py")
    state = dict(pid=os.getpid(), verified_shaders=[], provisions=0, backward_interactions=[],
                 allocator=[], host=[], mismatched_consumers=0)
    kernel = None

    def observe(frame, event, value):
        nonlocal kernel
        if event != "return" or value is None:
            return
        code = frame.f_code
        if code.co_name == "verified_shader" and os.path.realpath(code.co_filename) == entry:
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
    if path.name.startswith("real_installed-subgroup-tiles_") and path.name.endswith("_installed-resume" + suffix):
        install(path.with_name(path.name.removesuffix(suffix) + ".tiles.json"),
                Path(sysconfig.get_paths()["purelib"]).resolve())
