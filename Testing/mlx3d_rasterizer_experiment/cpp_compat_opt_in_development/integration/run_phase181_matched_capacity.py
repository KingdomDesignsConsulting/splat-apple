"""Dense QHD factorial retry and allocator-cache experiment."""
import gc
import json
from pathlib import Path
import re
from statistics import median
import sys
import time
from unittest.mock import patch

from phase138_checkpoint import hash_inventory, utc_now
from phase140_gpu_lease import require_inherited_lease
from phase147_evidence import indexed, parity, verify_interval
from qualification_common import HERE, ROOT, command, digest, invariants, inventory, metadata, write_report
from run_phase164_dense import launch, memory, parser, release_api, render_frame, scene, trace
from run_phase166_168_workloads import sorter_module
import run_phase140_143 as harness

CEILING = 35
PRIOR = "qualification_evidence/phase171_180/phase171_history_1.json"
LABELS = ("dense_first", "dense_1", "dense_2", "dense_3", "dense_4", "dense_5")
MODES = ("release", "phase155")
CELLS = ("fit_keep", "retry_keep", "fit_clear", "retry_clear")


def read(path):
    return json.loads(path.read_text())


def jobs(_):
    retained = read(HERE / PRIOR)
    result = []
    for block in range(4):
        old = next(w["result"] for w in retained["workers"]
                   if w["result"]["job"]["block"] == block and w["result"]["job"]["mode"] == "release")
        cells = CELLS[block:] + CELLS[:block]
        if block % 2:
            cells = cells[::-1]
        for position, cell in enumerate(cells):
            for mode in MODES[::1 if (position+block)%2==0 else -1]:
                final = old["frames"][0]["counts"]
                result.append(dict(kind="factorial",workload="dense_qhd",density=cell,block=block,mode=mode,
                                   seed=old["job"]["seed"],prior=old["inherited_reserve"],
                                   active=final["active"],target=final["sorted"],gpu_ceiling=CEILING))
    return result


def stable_gate(report, *, settle_seconds):
    if settle_seconds:
        print(f"GPU_SETTLE {settle_seconds}s after prior worker",flush=True)
        time.sleep(settle_seconds)
    attempts = []
    report["gpu_gate_attempts"].append(attempts)
    for number in range(1,13):
        rc, output, _ = command(["ioreg","-r","-c","AGXAccelerator","-d","1"],timeout=10)
        raw=re.findall(r'"Device Utilization %"\s*=\s*(\d+)',output)
        util=max(map(int,raw),default=None) if not rc else None
        passes=util is not None and 0 <= util <= CEILING
        row=dict(attempt=number,utc=utc_now(),utilization_pct=util,status="PASS" if passes else "BUSY")
        attempts.append(row)
        print(f"GPU_GATE {row} ceiling={CEILING}%",flush=True)
        if passes and len(attempts)>=2 and attempts[-2]["status"]=="PASS":
            confirmations=attempts[-2:]
            verify_interval(confirmations)
            return dict(utilization_pct=util,confirmations=confirmations,attempts=attempts,ceiling=CEILING)
        if number<12:
            time.sleep(2.1 if passes else 10)
    raise RuntimeError("GPU admission did not obtain two consecutive readings at or below 35%")


def verify(directory,label,job,manifest):
    marker=directory/(label+".checkpoint.json")
    if not marker.exists():
        return None
    row=read(marker)
    gate=row["gate"]
    samples=gate["confirmations"]
    if (row["job"]!=job or row["manifest"]!=manifest or row["returncode"]!=0
            or job["gpu_ceiling"]!=CEILING or gate["ceiling"]!=CEILING
            or len(samples)!=2 or gate["attempts"][-2:]!=samples
            or any(s["status"]!="PASS" or type(s["utilization_pct"]) is not int
                   or not 0<=s["utilization_pct"]<=CEILING for s in samples)
            or gate["utilization_pct"]!=samples[-1]["utilization_pct"]
            or type(row["free_memory_pct"]) is not int or not 20<=row["free_memory_pct"]<=100):
        raise ValueError(f"Invalid Phase 181 checkpoint: {label}")
    verify_interval(samples)
    for suffix,key in ((".json","report_sha"),(".log","log_sha")):
        if digest(directory/(label+suffix))!=row[key]:
            raise ValueError(f"Checkpoint hash mismatch: {label}{suffix}")
    data=read(directory/(label+".json"))
    if data["job"]!=job or data["status"]!="PASS" or not data["output_checksums"]:
        raise ValueError(f"Unexpected Phase 181 output: {label}")
    return row,data


def summarize(rows,phase):
    results=list(indexed(rows,jobs(phase)).values())
    matrix=[]
    for block in range(4):
        records=[row for row in results if row["job"]["block"]==block]
        reference=next(row for row in records if row["job"]["mode"]=="release" and
                       row["job"]["density"]=="fit_keep")
        modes={}
        for row in records:
            parity(reference["output_checksums"],row["output_checksums"],LABELS)
            frames=row["frames"]
            expected=[row["job"]["prior"],row["job"]["target"]] if row["job"]["density"].startswith("retry") else [row["job"]["target"]]
            if [x["slots"] for x in frames[0]["routes"]]!=expected:
                raise ValueError("Unexpected first-frame retry trace")
            target=row["job"]["target"]
            active=row["job"]["active"]
            if any([x["route"] for x in f["routes"]]!=["radix4"]*len(f["routes"])
                   or f["counts"]["sorted"]!=target or f["counts"]["active"]!=active
                   for f in frames) or any([x["slots"] for x in f["routes"]]!=[target] for f in frames[1:]):
                raise ValueError("Dense route or capacity did not match the original fixture")
            mode=row["job"]["mode"]
            cell=row["job"]["density"]
            modes.setdefault(mode,{})[cell]=dict(first=frames[0]["wall_ms"],
                warm=median(f["wall_ms"] for f in frames[1:]),before=row["before_intervention"],
                after=row["after_intervention"],clear_ms=row["intervention_ms"],
                first_routes=frames[0]["routes"],peak=max(f["memory"]["peak"] for f in frames),
                dense_live=max(f["memory"]["active"] for f in frames))
        matrix.append(dict(block=block,seed=reference["job"]["seed"],cells=modes))
    return matrix


def worker(args):
    require_inherited_lease()
    sys.path.insert(0,str(ROOT))
    import mlx.core as mx
    import numpy as np
    from mlx_gs.core.gaussians import Gaussians
    from mlx_gs.renderer.experimental_m4 import ExperimentalM4Renderer
    from bench_phase49_breakdown import camera

    job=json.loads(args.worker)
    mx.set_cache_limit(6*2**30)
    base=scene(mx,np,Gaussians,job["seed"],700000)
    dense=Gaussians(means=base.means*mx.array([.78,.78,1.]),scales=base.scales+np.log(1.14),
        quaternions=base.quaternions,opacities=base.opacities,sh_coeffs=base.sh_coeffs)
    mx.eval(dense.means,dense.scales)
    engine=(release_api().PersistentCppCompatRenderer(base) if job["mode"]=="release"
            else ExperimentalM4Renderer(base,supported_device=True))
    history=[render_frame(mx,np,engine,camera(2560,1440,3+i//2),f"moderate_{i}",hash_rgb=False)
             for i in range(5)]
    engine.update(dense)
    if engine._renderer._capacity!=job["prior"]:
        raise ValueError("Inherited reserve differs from frozen control")
    del base
    gc.collect()
    before=memory(mx)
    started=time.perf_counter()
    if job["density"].endswith("_clear"):
        mx.clear_cache()
    intervention_ms=(time.perf_counter()-started)*1000
    after=memory(mx)
    if job["density"].startswith("fit"):
        engine._renderer._capacity=job["target"]
    frames=[]
    from contextlib import ExitStack
    for tag in LABELS:
        routes=[]
        with ExitStack() as stack:
            trace(sorter_module(engine),stack,routes)
            result=render_frame(mx,np,engine,camera(2560,1440,3),tag)
        frames.append(dict(result,routes=routes))
    write_report(args.out,dict(status="PASS",job=job,invariants=invariants(),runtime=metadata(),
        dependency_inventory_sha=hash_inventory(inventory()),frames=frames,history=history,
        output_checksums={f["tag"]:f["rgb"] for f in frames},before_intervention=before,
        after_intervention=after,intervention_ms=intervention_ms,
        thermal=command(["pmset","-g","therm"])[1].strip()))
    return 0


if __name__=="__main__":
    args=parser().parse_args()
    if args.worker:
        sys.exit(worker(args))
    with patch.object(harness,"stable_gpu_gate",stable_gate),patch.object(harness,"verify",verify):
        sys.exit(launch(args,"181",Path(__file__).name,jobs,summarize,
            ("run_phase164_dense.py","run_phase166_168_workloads.py","phase166_scene_inputs.py",PRIOR)))
