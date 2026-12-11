"""Qualify experimental projection reuse behind the existing serial M4 supervisor."""
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import sleep
from unittest.mock import patch

import phase191_training_lease as training_lease
import run_phase181_matched_capacity as admission
from phase138_checkpoint import hash_inventory
from phase140_gpu_lease import require_inherited_lease
from phase147_evidence import indexed
from qualification_common import HERE, ROOT, command, digest, invariants, inventory, metadata, write_report
from run_phase164_dense import parser
from run_phase231_foundation import campaign
from run_phase297_replay import check, resource
from run_phase334_kitchen_final import GPU_CEILING, shared_admission
from run_phase375_integrated_directional_vjp import PINS as DIRECTIONAL_PINS
from run_phase380_directional_room_restart import PINS as ROOM_PINS
from run_phase382_fork_optimizer import FORK, FORK_SHA

import phase383_cold_restart as restart
import phase383_projection_cost as cost

STAGE = "383"
CONTRACT = "phase291_320/PHASE383_PROJECTION_QUALIFICATION_CONTRACT.md"
WHEELS = "phase291_320/wheels.json"
RUNTIME_PINS = {
    "mlx_gs/training/practical_session.py": "d59816d8ab28521ccb48ce2fb0bbfc2193708e5bc5920b8e7c261114595641b9",
    "mlx_gs/training/practical_checkpoint.py": "d9c004fafbfb6eec6adc06b41e6c732d79946e035fce209531dae5d53c3d012d",
}
SOURCES = tuple(dict.fromkeys((
    *restart.SOURCES, *cost.SOURCES, *DIRECTIONAL_PINS,
    *("../../../../" + path for path in (*ROOM_PINS, *RUNTIME_PINS)),
    FORK, CONTRACT, WHEELS, "phase383_cold_restart.py", "phase383_projection_cost.py",
    "run_phase297_replay.py", "run_phase334_kitchen_final.py",
    "run_phase375_integrated_directional_vjp.py", "run_phase382_fork_optimizer.py",
)))


def jobs(stage):
    check(stage == STAGE and GPU_CEILING == 15 and digest(HERE / FORK) == FORK_SHA and
          all(digest(HERE / name) == sha for name, sha in DIRECTIONAL_PINS.items()) and
          all(digest(ROOT / name) == sha for name, sha in (ROOM_PINS | RUNTIME_PINS).items()),
          "Frozen projection or training source differs")
    matrix = restart.jobs() + cost.jobs()
    check([job["block"] for job in matrix] == list(range(6)) and
          all(job["gpu_ceiling"] == GPU_CEILING and job["stage"] == stage for job in matrix),
          "Unexpected projection qualification matrix")
    return matrix


def worker(args):
    fd = require_inherited_lease()
    job = json.loads(args.worker)
    check(job in jobs(STAGE), "Unexpected native projection qualification worker")
    wheels = json.loads((args.out.parent / "wheel_cache_manifest.json").read_bytes())
    check(wheels == json.loads((HERE / WHEELS).read_bytes()) and not wheels["missing"],
          "Projection qualification dependencies differ")
    try:
        if job["workload"] == "projection-restart":
            result = restart.execute(args.out.parent, job, fd)
        else:
            import mlx.core as mx

            mx.set_cache_limit(6 * 2**30)
            before = resource(mx)
            with mx.stream(mx.gpu):
                result = cost.execute(mx, job, args.out.parent)
            result["resources"] = [before, resource(mx)]
        check(require_inherited_lease() == fd, "Projection qualification worker lease changed")
    finally:
        sleep(4)
    checksum = sha256(json.dumps(result, sort_keys=True, allow_nan=False).encode()).hexdigest()
    write_report(args.out, dict(status="PASS", job=job, invariants=invariants(), runtime=metadata(),
                               dependency_inventory_sha=hash_inventory(inventory()), result=result,
                               output_checksums={"result": checksum}))
    return 0


def summarize(rows, stage):
    results = sorted(indexed(rows, jobs(stage)).values(), key=lambda row: row["job"]["block"])
    recovery = restart.summarize([row["result"] for row in results[:4]])
    timing = cost.summarize([row["result"] for row in results[4:]])
    return dict(recovery=recovery, timing=timing, projection_reuse="experimental")


def main():
    cli = parser()
    cli.add_argument("--cpu-preflight", action="store_true")
    args = cli.parse_args()
    if args.worker:
        return worker(args)
    if args.cpu_preflight:
        write_report(args.out, dict(status="PASS", phase=STAGE, jobs=jobs(STAGE),
                                   source_sha256={name: digest(HERE / name) for name in SOURCES},
                                   target_reads=0))
        return 0
    rc, cpu, _ = command(["sysctl", "-n", "machdep.cpu.brand_string"], timeout=10)
    check(rc == 0 and cpu.strip() == "Apple M4", "Verified Apple M4 host required")
    with (patch.object(admission, "CEILING", GPU_CEILING),
          patch.object(training_lease, "stable_gate", shared_admission)):
        return campaign(args, STAGE, Path(__file__).name, jobs, summarize, SOURCES)


if __name__ == "__main__":
    sys.exit(main())
