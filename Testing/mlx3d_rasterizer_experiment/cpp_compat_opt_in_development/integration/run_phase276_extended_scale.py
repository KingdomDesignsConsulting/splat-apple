"""Qualify larger short runs and longer independent dynamic recovery trials."""
import json
from pathlib import Path
import sys

from phase138_checkpoint import hash_inventory
from phase140_gpu_lease import require_inherited_lease
from phase147_evidence import indexed
from qualification_common import ROOT, invariants, inventory, metadata, write_report
from run_phase164_dense import parser
from run_phase231_foundation import campaign
from run_phase261_integrated import SOURCES
from run_phase269_scale_recovery import run_scale


def jobs(stage):
    if stage == "276":
        population, size, steps, footprint = 50000, 512, 160, .014
        recovery, growth = [64, 128], 256
    else:
        population, size, steps, footprint = 25000, 256, 840, .025
        recovery, growth = [240, 480, 800], 1024
    return [
        dict(stage=stage, kind="synthetic", workload=f"{population}x{size}",
             density="bounded", mode="dynamic-frozen", block=block,
             n=population, w=size, h=size, seed=int(stage) * 100 + block,
             footprint=footprint, gpu_ceiling=35, steps=steps,
             recover_at=recovery, growth_budget=growth)
        for block in range(2)
    ]


def worker(args):
    require_inherited_lease()
    sys.path.insert(0, str(ROOT))
    import mlx.core as mx
    import numpy as np

    job = json.loads(args.worker)
    if job["stage"] not in ("276", "288") or job not in jobs(job["stage"]):
        raise ValueError("Unexpected extended scale job")
    mx.set_cache_limit(6 * 2**30)
    result = run_scale(mx, np, job, args.out.with_suffix(".private"))
    write_report(args.out, dict(status="PASS", job=job, invariants=invariants(),
        runtime=metadata(), dependency_inventory_sha=hash_inventory(inventory()),
        result=result, output_checksums={"state_sha": result["state_sha"]}))
    return 0


def summarize(rows, stage):
    return [dict(job=row["job"], result=row["result"])
            for row in indexed(rows, jobs(stage)).values()]


if __name__ == "__main__":
    cli = parser()
    cli.add_argument("--stage", choices=("276", "288"), default="276")
    args = cli.parse_args()
    sys.exit(worker(args) if args.worker else campaign(
        args, args.stage, Path(__file__).name, jobs, summarize,
        (*SOURCES, "run_phase201_foundation.py", "run_phase269_scale_recovery.py")))
