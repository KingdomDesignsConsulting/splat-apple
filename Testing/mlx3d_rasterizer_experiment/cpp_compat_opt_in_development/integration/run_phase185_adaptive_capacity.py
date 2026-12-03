"""Qualification of the opt-in adaptive preflight and its transactional work limits."""
from contextlib import ExitStack
import gc
import json
from pathlib import Path
from statistics import median
import sys
from types import SimpleNamespace
from unittest.mock import patch

from phase138_checkpoint import hash_inventory
from phase140_gpu_lease import require_inherited_lease
from phase147_evidence import indexed, parity
from qualification_common import (HERE, ROOT, command, digest, invariants, inventory,
                                  memory_pressure_gate, metadata, write_report)
from run_phase164_dense import launch, memory, parser, render_frame, scene, trace
from run_phase166_168_workloads import sorter_module
from run_phase175_180_architecture import contracts
from run_phase181_matched_capacity import CEILING, stable_gate, verify
from run_phase183_preflight_lifecycle import (DEPENDENCIES, PREFLIGHT_SHA, SOURCES,
                                              jobs as lifecycle_jobs, scene_hash)
import run_phase140_143 as harness


ORDERS = (
    ("phase155","phase182","adaptive"), ("phase182","adaptive","phase155"),
    ("adaptive","phase155","phase182"), ("adaptive","phase182","phase155"),
)
LABELS = tuple(f"dense_{i:03d}" for i in range(1, 26))


def jobs(_):
    base = [j for j in lifecycle_jobs("183") if j["mode"]=="preflight"]
    return [
        dict(kind="contracts", workload="api", density="contract", block=0, mode="adaptive",
             seed=0, gpu_ceiling=CEILING),
        *[dict(j, kind="adaptive", frames=len(LABELS), mode=mode)
          for j in base for mode in ORDERS[j["block"]]],
        dict(base[0], kind="recovery", frames=1, mode="adaptive"),
    ]


def replay_failure(engine, dense, view):
    from workload_budgets import WorkloadBudget, WorkloadLimitError

    original = engine._renderer
    capacity_before = original._capacity
    module = sorter_module(engine)
    observed = []

    def check_failure(name, expected, operation):
        try:
            operation()
        except expected:
            observed.append(name)
        else:
            raise ValueError(f"Expected {name} rejection")
        if (engine._renderer is not original or original._capacity != capacity_before
                or not engine._pending or engine.last_preflight is not None):
            raise ValueError(f"Failure corrupted transition state for {name}")

    engine._workload_budget = WorkloadBudget(max_gaussians=1)
    check_failure("scene", WorkloadLimitError, lambda:engine.update(dense))
    engine._workload_budget = None
    check_failure("camera", (TypeError, ValueError), lambda:engine.render(SimpleNamespace(W=0)))
    engine._workload_budget = WorkloadBudget(max_sorted_slots=capacity_before)
    with patch.object(module, "_expand_kernel", side_effect=AssertionError("Expansion before budget approval")):
        check_failure("sort budget", WorkloadLimitError, lambda:engine.render(view))
    engine._workload_budget = None
    with patch.object(module, "_expand_kernel", side_effect=MemoryError("Injected expansion allocation failure")):
        check_failure("allocation", MemoryError, lambda:engine.render(view))
    return observed


def worker(args):
    require_inherited_lease()
    sys.path.insert(0, str(ROOT))
    import mlx.core as mx
    import numpy as np
    from bench_phase49_breakdown import camera
    from mlx_gs.core.gaussians import Gaussians
    from mlx_gs.renderer import mlx3d_cpp_compat as adapter
    from mlx_gs.renderer.experimental_m4 import ExperimentalM4Renderer
    from phase182_capacity_preflight import PreflightM4Renderer
    from phase185_adaptive_capacity import AdaptivePreflightM4Renderer

    job = json.loads(args.worker)
    if job not in jobs("185") or hash_inventory(inventory()) != DEPENDENCIES:
        raise ValueError("Unexpected workload or dependency inventory")
    mx.set_cache_limit(6*2**30)

    def adaptive(data, *, telemetry=None, **kwargs):
        return AdaptivePreflightM4Renderer(data, supported_device=True, capacity_preflight=True, **kwargs)

    if job["kind"]=="contracts":
        return contracts(args, job, adapter, adaptive)
    base = scene(mx, np, Gaussians, job["seed"], 700000)
    dense = Gaussians(means=base.means*mx.array([.78,.78,1.]),
                      scales=base.scales+np.log(1.14), quaternions=base.quaternions,
                      opacities=base.opacities, sh_coeffs=base.sh_coeffs)
    mx.eval(dense.means, dense.scales)
    scene_identity = {"moderate":scene_hash(np,base), "dense":scene_hash(np,dense)}
    mode = job["mode"]
    if mode == "adaptive":
        engine = adaptive(base)
    else:
        factory = ExperimentalM4Renderer if mode=="phase155" else PreflightM4Renderer
        engine = factory(base, supported_device=True)
    history = [render_frame(mx,np,engine,camera(2560,1440,3+i//2),f"moderate_{i}",hash_rgb=False)
               for i in range(5)]
    engine.update(dense)
    if engine._renderer._capacity != job["prior"]:
        raise ValueError("Matched predecessor failed")
    del base
    gc.collect()
    transition = memory(mx)
    view = camera(2560,1440,3)
    module = sorter_module(engine)
    failures = replay_failure(engine,dense,view) if job["kind"]=="recovery" else []
    frames = []
    for tag in LABELS[:job["frames"]]:
        routes = []
        with ExitStack() as stack:
            trace(module,stack,routes)
            row = render_frame(mx,np,engine,view,tag)
        frames.append(dict(row,routes=routes,preflight=getattr(engine,"last_preflight",None)))
    write_report(args.out, dict(
        status="PASS", job=job, invariants=invariants(), runtime=metadata(),
        dependency_inventory_sha=DEPENDENCIES, scene_identity=scene_identity, history=history,
        gpu_ceiling=CEILING, frames=frames, transition_memory=transition,
        output_checksums={row["tag"]:row["rgb"] for row in frames}, failures=failures,
        system_free_pct=memory_pressure_gate(), thermal=command(["pmset","-g","therm"])[1].strip(),
    ))
    return 0


def summarize(rows, phase):
    output = list(indexed(rows,jobs(phase)).values())
    matrix = []
    for block in range(4):
        modes = {r["job"]["mode"]:r for r in output if r["job"]["kind"]=="adaptive" and r["job"]["block"]==block}
        reference = modes["phase155"]
        metrics = {}
        for mode,row in modes.items():
            job = row["job"]
            parity(reference["output_checksums"],row["output_checksums"],LABELS)
            if row["scene_identity"] != reference["scene_identity"] or row["system_free_pct"] < 20:
                raise ValueError("Unmatched geometry or system memory")
            for i,frame in enumerate(row["frames"]):
                target = [job["target"]]
                if i==0 and mode=="phase155":
                    target.insert(0,job["prior"])
                if ([r["slots"] for r in frame["routes"]] != target or
                        any(r["route"]!="radix4" for r in frame["routes"]) or
                        frame["counts"]["active"] != job["active"] or
                        frame["counts"]["sorted"] != job["target"] or
                        bool(frame["preflight"]) != (i==0 and mode!="phase155")):
                    raise ValueError("Changed route, slots or preflight activity")
            times = [f["wall_ms"] for f in row["frames"]]
            metrics[mode] = dict(first=times[0],warm=median(times[1:]),total=sum(times),
                                 plan_ms=(row["frames"][0]["preflight"] or {}).get("ms"),
                                 first_cache=row["frames"][0]["memory"]["cache"],
                                 peak=max(f["memory"]["peak"] for f in row["frames"]),
                                 last_memory=row["frames"][-1]["memory"])
        matrix.append(dict(block=block,mode_metrics=metrics))
    recovery, = (r for r in output if r["job"]["kind"]=="recovery")
    fresh, = (r for r in output if r["job"]["kind"]=="adaptive" and
              r["job"]["block"]==0 and r["job"]["mode"]=="adaptive")
    if (recovery["output_checksums"][LABELS[0]] != fresh["output_checksums"][LABELS[0]]
            or recovery["failures"] != ["scene","camera","sort budget","allocation"]
            or [(s["route"],s["slots"]) for s in recovery["frames"][0]["routes"]] !=
                [("radix4",recovery["job"]["target"])]):
        raise ValueError("Exact recovery after injected failures did not pass")
    contract, = (r for r in output if r["job"]["kind"]=="contracts")
    return dict(benchmarks=matrix, recovery=recovery["failures"], contracts=contract["contracts"])


if __name__ == "__main__":
    args = parser().parse_args()
    if args.worker:
        sys.exit(worker(args))
    if digest(HERE/"phase182_capacity_preflight.py") != PREFLIGHT_SHA:
        raise ValueError("Frozen Phase 182 candidate differs")
    with patch.object(harness,"stable_gpu_gate",stable_gate),patch.object(harness,"verify",verify):
        sys.exit(launch(args,"185",Path(__file__).name,jobs,summarize,
                        (*SOURCES,"run_phase183_preflight_lifecycle.py","run_phase175_180_architecture.py",
                         "phase185_adaptive_capacity.py","workload_budgets.py")))
