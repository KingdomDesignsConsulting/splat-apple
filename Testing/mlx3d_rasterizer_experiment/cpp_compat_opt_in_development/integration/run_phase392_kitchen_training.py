"""Run the frozen Kitchen training archives under the existing serial M4 lease."""

from hashlib import sha256
import json
from pathlib import Path
import sys
from time import sleep
from unittest.mock import patch

import phase191_training_lease as training_lease
import phase392_kitchen_training as experiment
import run_phase181_matched_capacity as admission
from phase138_checkpoint import hash_inventory
from phase140_gpu_lease import require_inherited_lease
from phase147_evidence import indexed
from qualification_common import HERE, command, digest, invariants, inventory, metadata, write_report
from run_phase164_dense import parser
from run_phase231_foundation import campaign
from run_phase297_replay import check
from run_phase334_kitchen_final import GPU_CEILING, shared_admission

STAGE = "392"
CONTRACT = "phase291_320/PHASE392_KITCHEN_TIME_TO_QUALITY_CONTRACT.md"
WHEELS = "phase291_320/wheels.json"
SOURCES = tuple(dict.fromkeys((*experiment.SOURCES, CONTRACT, WHEELS,
                              "run_phase334_kitchen_final.py", "run_phase181_matched_capacity.py")))


def jobs(stage):
    matrix = experiment.jobs()
    check(stage == STAGE and [job["block"] for job in matrix] == list(range(6)) and
          all(job["gpu_ceiling"] == GPU_CEILING == 15 and job["stage"] == stage for job in matrix),
          "Unexpected frozen Kitchen archive matrix or GPU ceiling")
    return matrix


def worker(args):
    fd = require_inherited_lease()
    job = json.loads(args.worker)
    check(job in jobs(STAGE), "Unexpected Kitchen archive worker")
    expected = json.loads((HERE / WHEELS).read_bytes())
    actual = json.loads((args.out.parent / "wheel_cache_manifest.json").read_bytes())
    check(actual == expected and not actual["missing"], "Native archive dependencies differ")
    try:
        result = experiment.execute(args.out.parent, job, fd)
        check(require_inherited_lease() == fd, "Kitchen archive worker lost the GPU lease")
    finally:
        sleep(4)
    output_hash = sha256(json.dumps(result, sort_keys=True, allow_nan=False).encode()).hexdigest()
    write_report(args.out, dict(status="PASS", job=job, invariants=invariants(), runtime=metadata(),
                               dependency_inventory_sha=hash_inventory(inventory()), result=result,
                               output_checksums={"result": output_hash, "archive": result["archive_sha256"]}))
    return 0


def summarize(rows, stage):
    records = sorted(indexed(rows, jobs(stage)).values(), key=lambda row: row["job"]["block"])
    return experiment.summarize([row["result"] for row in records])


def main():
    cli = parser()
    cli.add_argument("--cpu-preflight", action="store_true")
    args = cli.parse_args()
    if args.worker:
        return worker(args)
    if args.cpu_preflight:
        write_report(args.out, dict(status="PASS", phase=STAGE, jobs=jobs(STAGE),
                                   source_sha256={name: digest(HERE / name) for name in SOURCES},
                                   target_image_reads=0))
        return 0
    check(args.resume_from is None and args.stop_after is None, "Use a fresh complete six-worker timing campaign")
    rc, cpu, _ = command(["sysctl", "-n", "machdep.cpu.brand_string"], timeout=10)
    check(rc == 0 and cpu.strip() == "Apple M4", "Verified Apple M4 host required")
    with (patch.object(admission, "CEILING", GPU_CEILING),
          patch.object(training_lease, "stable_gate", shared_admission)):
        return campaign(args, STAGE, Path(__file__).name, jobs, summarize, SOURCES)


if __name__ == "__main__":
    sys.exit(main())
