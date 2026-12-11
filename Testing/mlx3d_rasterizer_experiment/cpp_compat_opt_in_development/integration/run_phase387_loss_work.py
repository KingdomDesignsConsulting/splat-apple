"""Qualify the experimental three-lane loss VJP using the shared M4 supervisor."""
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import sleep
from unittest.mock import patch

import phase191_training_lease as training_lease
import phase387_loss_work as experiment
import run_phase181_matched_capacity as admission
from phase138_checkpoint import hash_inventory
from phase140_gpu_lease import require_inherited_lease
from phase147_evidence import indexed
from qualification_common import HERE, command, digest, invariants, inventory, metadata, write_report
from run_phase164_dense import parser
from run_phase231_foundation import campaign
from run_phase297_replay import check, resource
from run_phase334_kitchen_final import GPU_CEILING, shared_admission

STAGE = "387"
CONTRACT = "phase291_320/PHASE387_THREE_LANE_LOSS_CONTRACT.md"
WHEELS = "phase291_320/wheels.json"
SOURCES = tuple(dict.fromkeys((
    *experiment.SOURCES, "phase387_loss_work.py", CONTRACT, WHEELS,
    "run_phase297_replay.py", "run_phase334_kitchen_final.py", "run_phase181_matched_capacity.py",
)))


def jobs(stage):
    matrix = experiment.jobs()
    check(stage == STAGE and len(matrix) == 2 and [job["block"] for job in matrix] == [0, 1] and
          all(job["stage"] == stage and job["gpu_ceiling"] == GPU_CEILING == 15 for job in matrix),
          "Unexpected loss-work jobs or admission ceiling")
    return matrix


def worker(args):
    fd = require_inherited_lease()
    job = json.loads(args.worker)
    check(job in jobs(STAGE), "Unexpected loss-work worker")
    wheels = json.loads((args.out.parent / "wheel_cache_manifest.json").read_bytes())
    check(wheels == json.loads((HERE / WHEELS).read_bytes()) and not wheels["missing"],
          "Native loss-work dependencies differ")
    import mlx.core as mx

    mx.set_cache_limit(6 * 2**30)
    try:
        before = resource(mx)
        with mx.stream(mx.gpu):
            result = experiment.execute(mx, job, args.out.parent)
        result["worker_resources"] = [before, resource(mx)]
        check(require_inherited_lease() == fd, "Loss-work worker lost its lease")
    finally:
        sleep(4)
    checksum = sha256(json.dumps(result, sort_keys=True, allow_nan=False).encode()).hexdigest()
    write_report(args.out, dict(status="PASS", job=job, invariants=invariants(), runtime=metadata(),
                               dependency_inventory_sha=hash_inventory(inventory()), result=result,
                               output_checksums={"result": checksum}))
    return 0


def summarize(rows, stage):
    records = sorted(indexed(rows, jobs(stage)).values(), key=lambda row: row["job"]["block"])
    scenes = {row["job"]["mode"]: row["result"] for row in records}
    check(set(scenes) == {"kitchen", "room"} and all(
        [case["case"] for case in scene["cases"]] == ["active", "ordinary"] for scene in scenes.values()
    ), "Loss-work result matrix is incomplete")
    adjoints_exact = all(scene["intermediate_adjoint_equality"] for scene in scenes.values())
    exact = adjoints_exact and all(scene["exact_gate"] for scene in scenes.values())
    return dict(scenes=scenes, exact_gate=exact, intermediate_adjoint_gate=adjoints_exact,
                cost_gate=exact and all(scene["cost_gate"] for scene in scenes.values()),
                scope="isolated three-lane convolution input VJP")


def main():
    cli = parser()
    cli.add_argument("--cpu-preflight", action="store_true")
    args = cli.parse_args()
    if args.worker:
        return worker(args)
    if args.cpu_preflight:
        write_report(args.out, dict(status="PASS", phase=STAGE, jobs=jobs(STAGE),
                                   source_sha256={name: digest(HERE / name) for name in SOURCES}))
        return 0
    rc, cpu, _ = command(["sysctl", "-n", "machdep.cpu.brand_string"], timeout=10)
    check(rc == 0 and cpu.strip() == "Apple M4", "Verified Apple M4 host required")
    with (patch.object(admission, "CEILING", GPU_CEILING),
          patch.object(training_lease, "stable_gate", shared_admission)):
        return campaign(args, STAGE, Path(__file__).name, jobs, summarize, SOURCES)


if __name__ == "__main__":
    sys.exit(main())
