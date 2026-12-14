"""Compare corrected source and isolated installed Room population fixtures."""

from hashlib import sha256
import json
import os
from pathlib import Path
import sys
from time import sleep
from unittest.mock import patch

import phase140_gpu_lease as lease
import phase412_gpu_admission as guard
import phase441_population_plan as planner
from qualification_common import HERE, command, digest, invariants, inventory, metadata, write_report
from run_phase297_replay import check

control, probe = planner.control, planner.probe
prior, installed = control.prior, control.installed
SOURCES = tuple(dict.fromkeys((*planner.SOURCES, Path(__file__).name, "phase412_gpu_admission.py",
                              Path(guard.profile.__file__).name, *guard.profile.SOURCES)))
MODES = ("source", "installed")


def jobs(stage, controls, hashes):
    check(len(hashes) == int(stage)-441 and prior.GPU_CEILING == 15, "Wrong parent sequence or ceiling")
    proof = controls[0]
    return [dict(stage=stage, kind="synthetic", workload="renderer-population", density="room", mode=mode,
                 seed=38001, block=i, gpu_ceiling=15, prior_sha256=hashes[:], observer=digest(HERE / planner.EXTRA[0]),
                 wheel_sha256=proof["wheel_sha256"], fixture=control.coverage.identity(proof["schedules"][stage]),
                 checkpoint_sha256=proof["checkpoint_sha256"]) for i, mode in enumerate(MODES)]


def validate(job, process, data, out, manifest):
    stage = job["stage"]
    oracle = data["oracle"]
    check(data["status"] == "PASS" and data["pid"] == process["cli_pid"] and data["stage"] == stage and
          data["mode"] == job["mode"] and process["lease_inherited"] and 0 < process["wall_seconds"] <= 240 and
          oracle["interactions"] == 76 and oracle["cut"] == oracle["stopped"] == 289 and
          0 <= oracle["max_abs"] <= oracle["tolerance"] == probe.TOL and
          len(data["hosts"]) == 2+2*len(manifest["cases"]) and
          all(host["free_memory_pct"] >= 20 and host["thermal"] for host in data["hosts"]) and
          all(0 <= data[k]["cache"] <= probe.CAP and 0 <= data[k]["active"] <= control.LIMIT-data[k]["cache"]
              for k in ("before", "after")), "Tiny oracle, child or resource receipt differs")
    expected = [(item, count, trial) for item in manifest["cases"] for count in (1, item["copies"])
                for trial in range(1 if count == 1 else probe.REPEATS)]
    identities = []
    for row, (case, count, trial) in zip(data["rows"], expected, strict=True):
        signature = row["signature"]
        render, memory, plan = row["render"], row["allocator"], row["plan"]
        total = case["signature"]["interactions"]*count
        check(row["case"] == case["case"] and row["copies"] == count and row["population"] == count*probe.BASE and
              row["trial"] == trial and total == signature["interactions"] == render["interactions"] and
              total <= count*case["padded"] < 1_800_000 and 0 <= memory["cache"] <= probe.CAP and
              0 <= memory["active"] <= control.LIMIT-memory["cache"] and plan["ties"] >= total-total//count,
              "Population, tie, interaction, allocator or case identity differs")
        control.resource(dict(render, **signature), signature)
        identity = dict(case=case["case"], copies=count, png_sha256=row["png_sha256"], **signature)
        if trial == 0:
            folder = out / f"case-{case['case']}-x{count}"
            png = folder / "preview.png"
            check(prior.read(folder / "receipt.json") == identity and digest(png) == row["png_sha256"] and
                  (count > 1 or dict(**signature, png_sha256=digest(png)) == case["signature"]),
                  "Historical Room anchor, PNG bytes or publication differ")
            with prior.Image.open(png, formats=("PNG",)) as image:
                check(image.mode == "RGB" and list(image.size) == case["size"] and
                      sha256(image.tobytes()).hexdigest() == signature["decoded_sha256"], "RGB decode differs")
            identities.append(dict(**identity, plan=plan))
        else:
            check(identities[-1] == dict(**identity, plan=plan), "Repeated frame or tile plan differs")
    return dict(process=process, oracle=oracle, cases=identities, frames=len(expected),
                before=data["before"], after=data["after"], hosts=data["hosts"],
                render_samples=[row["render"] for row in data["rows"]])


def summarize(rows, matrix):
    workers = list(prior.indexed(rows, matrix).values())
    left, right = (row["result"] for row in workers)
    check([row["job"] for row in workers] == matrix and left["oracle"] == right["oracle"] and
          left["cases"] == right["cases"] and left["frames"] == right["frames"] and
          len({result["process"][k] for result in (left, right) for k in ("worker_pid", "cli_pid")}) == 4,
          "Source and installed candidate, order or precision differ")
    return dict(exact_source_installed=True, oracle=left["oracle"], cases=left["cases"], frames_per_mode=left["frames"],
                installed_wheel_sha256=control.compact.WHEEL, training_updates=0, source_image_reads=0,
                packed_target_reads=0, dev_reads=0, final_reads=0)


def history(controls, paths):
    (first, path), *others = paths
    check(digest(Path(path)) == first and prior.read(Path(path)) == planner.report(controls), "CPU plan changed")
    hashes = [first]
    for stage, (sha, name) in zip(probe.STAGES, others):
        matrix = jobs(stage, controls, hashes)
        report, folder, workers = control.archived(Path(name), sha, stage, matrix)
        check(report["matrix"] == summarize(workers, matrix) and
              all(report["manifest"]["scripts"][key] == digest(HERE / key) for key in SOURCES),
              "Retained population controls differ")
        for job, row in zip(matrix, workers, strict=True):
            observer = planner.OBSERVER if job["mode"] == "installed" else None
            raw = control.child(folder, row, observer)
            check(validate(job, *raw, controls[0]["schedules"][stage]) == row["result"]["result"],
                  "Retained frame, PNG, order, worker or schedule differs")
        hashes.append(sha)
    return hashes


def worker(args):
    fd = lease.require_inherited_lease()
    job = json.loads(args.worker)
    stage, mode = job["stage"], job["mode"]
    directory, name = args.out.parent, prior.label(job)
    try:
        controls = planner.binding(Path(os.environ["PHASE400_RESULTS"]))
        proof, checkpoint, descriptors = controls
        manifest = proof["schedules"][stage]
        wheels = prior.read(directory / "wheel_cache_manifest.json")
        check(job in jobs(stage, controls, job["prior_sha256"]) and not wheels["missing"] and
              wheels == prior.read(HERE / control.coverage.WHEELS), "Unexpected population job or dependencies")
        folder = directory / (name + ".fixture")
        folder.mkdir(mode=0o700)
        for case in manifest["cases"]:
            index = case["case"]
            with (folder / f"case-{index}.json").open("xb") as stream:
                stream.write(control.coverage.canonical(descriptors[index]))
        path = folder / "schedule.json"
        write_report(path, manifest)
        out = directory / (name + ".private")
        arguments = [mode, stage, str(path), digest(path), str(checkpoint), str(out)]
        if mode == "installed":
            site = installed.site_packages(Path(os.environ["PHASE344_WORK"]))
            check(all(digest(site / Path(key).name) == digest(HERE / key)
                      for key in (*planner.EXTRA, installed.OBSERVER_SOURCE)), "Installed observer bytes changed")
            with patch.object(installed.installed_v4, "package", control.compact.package):
                process, data = installed.installed_v4.launch(directory, name, fd, planner.OBSERVER, arguments,
                                                               installed.installed_v4.PREVIEW_REQUIRED)
        else:
            module = control.coverage.SOURCE_OBSERVER.rsplit(".", 1)[0] + "." + planner.OBSERVER
            process = control.coverage.child(directory, name, fd, module, arguments)
            data = prior.read(directory / f"{name}.stdout.json")
        result = validate(job, process, data, out, manifest)
        check(guard.host_guard()["free_memory_pct"] >= 20 and lease.require_inherited_lease() == fd and
              digest(checkpoint) == proof["checkpoint_sha256"], "Lease, host or original checkpoint changed")
    finally:
        sleep(4)
    write_report(args.out, dict(status="PASS", job=job, invariants=invariants(), runtime=metadata(),
                 dependency_inventory_sha=prior.hash_inventory(inventory()), result=result,
                 output_checksums={k: process[k] for k in ("stdout_sha256", "stderr_sha256", "origin_sha256") if k in process}))
    return 0


def main():
    cli = prior.parser()
    cli.add_argument("--phase", choices=probe.STAGES)
    cli.add_argument("--control", nargs=2, action="append", metavar=("SHA256", "REPORT"), default=[])
    cli.add_argument("--cpu-preflight", action="store_true")
    args = cli.parse_args()
    check(not os.path.lexists(args.out), "Fresh results required")
    if args.worker:
        return worker(args)
    stage = args.phase
    check(stage in probe.STAGES and len(args.control) == int(stage)-441 and
          args.resume_from is None and args.stop_after is None, "Expected complete controls and fresh workers")
    with control.environment() as root:
        controls = planner.binding(root)
        matrix = jobs(stage, controls, history(controls, args.control))
        if args.cpu_preflight:
            check("mlx.core" not in sys.modules, "CPU preflight imported MLX")
            write_report(args.out, dict(status="PASS", phase=stage, jobs=matrix,
                         source_sha256={key: digest(HERE / key) for key in SOURCES},
                         source_image_reads=0, packed_target_reads=0, dev_reads=0, final_reads=0))
            return 0
        rc, cpu, _ = command(["sysctl", "-n", "machdep.cpu.brand_string"], timeout=10)
        check(args.attest_m4 and rc == 0 and cpu.strip() == "Apple M4", "Require Apple M4")
        with (control.compact.installed_environment() as work,
              patch.object(lease, "LEGACY", guard.LEGACY), patch.object(lease, "legacy_pids", guard.campaign_legacy_pids),
              patch.object(prior.admission, "CEILING", 15), patch.object(prior.training_lease, "stable_gate", guard.admission)):
            for key in planner.EXTRA:
                with (installed.site_packages(work) / Path(key).name).open("xb") as stream:
                    stream.write((HERE / key).read_bytes())
            return prior.campaign(args, stage, Path(__file__).name, lambda requested: matrix,
                                  lambda rows, requested: summarize(rows, matrix), SOURCES)


if __name__ == "__main__":
    raise SystemExit(main())
