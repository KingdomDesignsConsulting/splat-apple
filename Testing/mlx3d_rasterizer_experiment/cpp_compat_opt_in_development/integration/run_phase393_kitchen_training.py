"""Run six fresh archives of the second Kitchen seed under the shared M4 lease."""

from pathlib import Path
import sys
from unittest.mock import patch

import phase393_kitchen_training as experiment
import run_phase392_kitchen_training as previous

STAGE = "393"
CONTRACT = "phase291_320/PHASE393_KITCHEN_SECOND_SEED_CONTRACT.md"
SOURCES = tuple(dict.fromkeys((*experiment.SOURCES, CONTRACT, previous.WHEELS,
                              "run_phase334_kitchen_final.py", "run_phase181_matched_capacity.py")))


def jobs(stage):
    matrix = experiment.jobs()
    previous.check(stage == STAGE and [job["block"] for job in matrix] == list(range(6)) and
                   all(job["gpu_ceiling"] == previous.GPU_CEILING == 15 and job["stage"] == stage for job in matrix),
                   "Unexpected second-seed worker matrix")
    return matrix


def summarize(rows, stage):
    records = sorted(previous.indexed(rows, jobs(stage)).values(), key=lambda row: row["job"]["block"])
    return experiment.summarize([row["result"] for row in records])


def main():
    cli = previous.parser()
    cli.add_argument("--cpu-preflight", action="store_true")
    args = cli.parse_args()
    if args.worker:
        with (patch.object(previous, "STAGE", STAGE), patch.object(previous, "jobs", jobs),
              patch.object(previous, "experiment", experiment)):
            return previous.worker(args)
    if args.cpu_preflight:
        previous.write_report(args.out, dict(status="PASS", phase=STAGE, jobs=jobs(STAGE), target_image_reads=0,
                                            source_sha256={name: previous.digest(previous.HERE / name) for name in SOURCES}))
        return 0
    previous.check(args.resume_from is None and args.stop_after is None, "Use a fresh complete six-worker campaign")
    rc, cpu, _ = previous.command(["sysctl", "-n", "machdep.cpu.brand_string"], timeout=10)
    previous.check(rc == 0 and cpu.strip() == "Apple M4", "Verified Apple M4 host required")
    with (patch.object(previous.admission, "CEILING", previous.GPU_CEILING),
          patch.object(previous.training_lease, "stable_gate", previous.shared_admission)):
        return previous.campaign(args, STAGE, Path(__file__).name, jobs, summarize, SOURCES)


if __name__ == "__main__":
    sys.exit(main())
