"""Run the frozen Kitchen profile and installed Room workflow under the shared M4 lease."""
from contextlib import nullcontext
from hashlib import sha256
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
from time import monotonic, sleep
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

CONTRACT = "phase291_320/PHASE384_385_OVERNIGHT_CONTRACT.md"
WHEELS = "phase291_320/wheels.json"
SCRIPT = Path(__file__).name
COMMON_SOURCES = (CONTRACT, WHEELS, "run_phase334_kitchen_final.py",
                  "run_phase297_replay.py", "run_phase181_matched_capacity.py",
                  "run_phase231_foundation.py", "run_phase164_dense.py")


def configuration(stage, scene):
    if stage == "384":
        import phase384_v4_profile as implementation

        matrix = implementation.jobs(scene)
    else:
        check(stage == "385", "Invalid overnight stage")
        import phase385_installed_room as implementation

        matrix = implementation.jobs()
    check(matrix and all(j["stage"] == stage and j["gpu_ceiling"] == GPU_CEILING == 15 for j in matrix),
          "Invalid overnight job definitions or admission ceiling")
    sources = tuple(dict.fromkeys((*COMMON_SOURCES, *implementation.SOURCES, Path(implementation.__file__).name)))
    return implementation, matrix, sources


def worker(args):
    fd = require_inherited_lease()
    job = json.loads(args.worker)
    implementation, matrix, _ = configuration(job["stage"], job.get("scene", job["mode"]))
    check(job in matrix, "Unrecognized overnight job")
    wheels = json.loads((args.out.parent / "wheel_cache_manifest.json").read_bytes())
    check(wheels == json.loads((HERE / WHEELS).read_bytes()) and not wheels["missing"],
          "Unexpected isolated native dependencies")
    try:
        if job["stage"] == "384":
            import mlx.core as mx

            mx.set_cache_limit(6 * 2**30)
            before = resource(mx)
            with mx.stream(mx.gpu):
                result = implementation.execute(mx, job, args.out.parent)
            result["worker_resources"] = [before, resource(mx)]
        else:
            result = implementation.execute(args.out.parent, job, fd)
        check(require_inherited_lease() == fd, "Overnight worker lease changed")
    finally:
        sleep(4)
    checksum = sha256(json.dumps(result, sort_keys=True, allow_nan=False).encode()).hexdigest()
    write_report(args.out, dict(status="PASS", job=job, invariants=invariants(), runtime=metadata(),
                               dependency_inventory_sha=hash_inventory(inventory()), result=result,
                               output_checksums={"result": checksum}))
    return 0


def run_stage(args):
    implementation, matrix, sources = configuration(args.stage, args.scene)
    check(args.attest_m4 and args.stop_after is None and (args.resume_from is None or args.stage == "385"),
          "Overnight subcampaigns require an attested M4 and a supported restart")
    rc, cpu, _ = command(["sysctl", "-n", "machdep.cpu.brand_string"], timeout=10)
    check(rc == 0 and cpu.strip() == "Apple M4", "Verified Apple M4 host required")

    def summarize(rows, stage):
        check(stage == args.stage, "Overnight stage changed during aggregation")
        records = sorted(indexed(rows, matrix).values(), key=lambda row: row["job"]["block"])
        results = [row["result"] for row in records]
        return results[0] if stage == "384" else implementation.summarize(results)

    installed = implementation.installed_environment() if args.stage == "385" else nullcontext()
    with (installed, patch.object(admission, "CEILING", GPU_CEILING),
          patch.object(training_lease, "stable_gate", shared_admission)):
        return campaign(args, args.stage, SCRIPT, lambda stage: matrix, summarize, sources)


def retained_kitchen(path):
    path = path.resolve(strict=True)
    report = json.loads(path.read_bytes())
    implementation, matrix, _ = configuration("384", "kitchen")
    check(report["phase"] == "384" and report["status"] == "PASS" and len(report["workers"]) == 1 and
          report["manifest"]["jobs"] == matrix and
          all(digest(HERE / name) == report["manifest"]["scripts"][name] for name in implementation.SOURCES),
          "Retained Kitchen source or job differs")
    row = report["workers"][0]
    artifacts = path.with_name(path.stem + "_artifacts")
    with patch.object(admission, "CEILING", GPU_CEILING):
        check(admission.verify(artifacts, row["name"], matrix[0], report["manifest"])
              == (row["checkpoint"], row["result"]), "Retained Kitchen worker failed verification")
    check(row["result"]["result"] == report["matrix"] and report["matrix"]["exact_gate"],
          "Retained Kitchen summary or exact output gate differs")
    return report


def run_queue(args):
    check(args.attest_m4 and not args.out.exists(), "Require attestation and unused queue report path")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    start = monotonic()
    entries = []

    def run(stage, scene, label, seconds):
        resume = None
        for attempt in (1, 2):
            report = args.out.with_name(f"{args.out.stem}-{label}-{attempt}.json")
            check(not report.exists(), "Overnight subcampaign report already exists")
            argv = [sys.executable, str(HERE / SCRIPT), "--attest-m4", "--stage", stage,
                    "--scene", scene, "--out", str(report)]
            if resume:
                argv.extend(("--resume-from", str(resume)))
            if monotonic() - start + seconds > 3.25 * 3600:
                entries.append(dict(job=label, status="DEFERRED", reason="Closeout reserve"))
                return {}
            with subprocess.Popen(argv, cwd=ROOT, start_new_session=True) as process:
                try:
                    process.wait(timeout=seconds)
                except (subprocess.TimeoutExpired, KeyboardInterrupt) as exc:
                    os.killpg(process.pid, signal.SIGTERM)
                    process.wait(timeout=15)
                    interrupted = isinstance(exc, KeyboardInterrupt)
                    entries.append(dict(job=label, attempt=attempt, status="INCOMPLETE",
                                        reason="Interrupted" if interrupted else "Time budget reached"))
                    if interrupted:
                        raise
                    return {}
            data = json.loads(report.read_bytes()) if report.exists() else {}
            entries.append(dict(job=label, attempt=attempt, exit_code=process.returncode,
                                status=data.get("status", "NO_REPORT"),
                                workers=data.get("executed_verified", 0), report=report.name if data else None,
                                report_sha256=digest(report) if data else None))
            if data.get("status") != "INCOMPLETE" or attempt == 2:
                return data
            if data.get("executed_verified"):
                if stage != "385":
                    return data
                resume = report.with_name(report.stem + "_artifacts")
            sleep(15)

    status = "INCOMPLETE"
    try:
        if args.retained_kitchen:
            kitchen = retained_kitchen(args.retained_kitchen)
            entries.append(dict(job="kitchen", status="RETAINED", workers=1, report=args.retained_kitchen.name,
                                report_sha256=digest(args.retained_kitchen)))
        else:
            kitchen = run("384", "kitchen", "kitchen", 70 * 60)
        smoke = run("385", "room", "installed-room", 60 * 60)
        mandatory = kitchen.get("status") == smoke.get("status") == "PASS"
        if mandatory and kitchen["matrix"].get("room_confirmation_warranted") is True:
            run("384", "room", "room-profile", 35 * 60)
        else:
            entries.append(dict(job="room-profile", status="DEFERRED",
                                reason="Routing criterion or installed smoke prerequisite unmet"))
        status = "PASS" if mandatory else "INCOMPLETE"
    finally:
        write_report(args.out, dict(status=status, phases=entries, elapsed_seconds=monotonic() - start))
    return int(status != "PASS")


def main():
    cli = parser()
    operation = cli.add_mutually_exclusive_group()
    operation.add_argument("--cpu-preflight", action="store_true")
    operation.add_argument("--queue", action="store_true")
    cli.add_argument("--retained-kitchen", type=Path)
    cli.add_argument("--stage", choices=("384", "385"))
    cli.add_argument("--scene", choices=("kitchen", "room"), default="kitchen")
    args = cli.parse_args()
    if args.worker:
        return worker(args)
    if args.retained_kitchen and not args.queue:
        cli.error("--retained-kitchen requires --queue")
    if args.cpu_preflight:
        checks = {}
        for stage, scene in (("384", "kitchen"), ("385", "room"), ("384", "room")):
            _, matrix, sources = configuration(stage, scene)
            checks[f"{stage}-{scene}"] = dict(jobs=matrix,
                                            source_sha256={name: digest(HERE / name) for name in sources})
        write_report(args.out, dict(status="PASS", preflight=checks))
        return 0
    if args.queue:
        return run_queue(args)
    if args.stage is None:
        cli.error("--stage is required for a single native subcampaign")
    return run_stage(args)


if __name__ == "__main__":
    sys.exit(main())
