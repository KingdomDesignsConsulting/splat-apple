"""Run the compact-loss stage refresh with the shared M4 supervisor."""

from hashlib import sha256
import json
from pathlib import Path
from time import sleep
from unittest.mock import patch

import phase191_training_lease as training_lease
import phase398_compact_loss_profile as experiment
import run_phase181_matched_capacity as admission
from phase138_checkpoint import hash_inventory
from phase140_gpu_lease import require_inherited_lease
from phase147_evidence import indexed
from qualification_common import HERE, command, digest, invariants, inventory, metadata, write_report
from run_phase164_dense import parser
from run_phase231_foundation import campaign
from run_phase297_replay import check, resource
from run_phase334_kitchen_final import GPU_CEILING, shared_admission

STAGE = experiment.STAGE
WHEELS = "phase291_320/wheels.json"
CONTRACT = "phase291_320/PHASE398_COMPACT_LOSS_PROFILE_CONTRACT.md"
SOURCES = tuple(dict.fromkeys((
    *experiment.SOURCES, CONTRACT, WHEELS, "run_phase334_kitchen_final.py", "run_phase181_matched_capacity.py",
)))


def worker(args):
    fd = require_inherited_lease()
    job = json.loads(args.worker)
    check(job == experiment.binding(job["scene"])[1], "Unexpected compact profile worker")
    wheels = json.loads((args.out.parent / "wheel_cache_manifest.json").read_bytes())
    check(wheels == json.loads((HERE / WHEELS).read_bytes()) and not wheels["missing"],
          "Native compact profile dependencies differ")
    import mlx.core as mx

    mx.set_cache_limit(6 * 2**30)
    try:
        before = resource(mx)
        with mx.stream(mx.gpu):
            result = experiment.execute(mx, job, args.out.parent)
        result["worker_resources"] = [before, resource(mx)]
        check(require_inherited_lease() == fd, "Compact profile worker lost its GPU lease")
    finally:
        sleep(4)
    checksum = sha256(json.dumps(result, sort_keys=True, allow_nan=False).encode()).hexdigest()
    write_report(args.out, dict(status="PASS", job=job, invariants=invariants(), runtime=metadata(),
                               dependency_inventory_sha=hash_inventory(inventory()), result=result,
                               output_checksums={"result": checksum}))
    return 0


def main():
    cli = parser()
    cli.add_argument("--cpu-preflight", action="store_true")
    cli.add_argument("--scene", choices=experiment.SCENES, default="kitchen")
    args = cli.parse_args()
    if args.worker:
        return worker(args)
    if args.cpu_preflight:
        write_report(args.out, dict(status="PASS", phase=STAGE,
                                   jobs=[experiment.binding(scene)[1] for scene in experiment.SCENES],
                                   source_sha256={name: digest(HERE / name) for name in SOURCES}))
        return 0
    check(args.attest_m4 and args.resume_from is None and args.stop_after is None,
          "Compact profiling requires an attested fresh M4 scene job")
    rc, cpu, _ = command(["sysctl", "-n", "machdep.cpu.brand_string"], timeout=10)
    check(rc == 0 and cpu.strip() == "Apple M4", "Verified Apple M4 host required")
    matrix = [experiment.binding(args.scene)[1]]

    def summarize(rows, stage):
        check(stage == STAGE, "Unexpected compact profile summary phase")
        result, = indexed(rows, matrix).values()
        return result["result"]

    with (patch.object(admission, "CEILING", GPU_CEILING),
          patch.object(training_lease, "stable_gate", shared_admission)):
        return campaign(args, STAGE, Path(__file__).name, lambda stage: matrix, summarize, SOURCES)


if __name__ == "__main__":
    raise SystemExit(main())
