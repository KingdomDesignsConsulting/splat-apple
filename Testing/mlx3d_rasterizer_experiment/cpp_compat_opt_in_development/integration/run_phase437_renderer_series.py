"""Bounded installed renderer endurance, one admitted worker per independent schedule."""

from hashlib import sha256
import json
import os
from pathlib import Path
import sys
from time import sleep
from unittest.mock import patch

import phase140_gpu_lease as lease
import phase412_gpu_admission as guard
import phase436_renderer_controls as control
from qualification_common import HERE, command, digest, invariants, inventory, metadata, write_report
from run_phase297_replay import check

prior, installed = control.prior, control.installed
OBSERVER = "phase437_observe_renderer"
PROBE = "phase415_installed_filter_probe"
PROBE_SHA = "d5d89d81b5060d1fa9e843c5d479c5bf131359937a7cad7f5e65574ff3f65659"
STAGES = {"437": "anchor-four", "438": "alternate-eight", "439": "blocked-eight"}
FRAMES = 4096
EXTRA = (f"phase291_320/{OBSERVER}.py", f"phase291_320/{PROBE}.py")
SOURCES = tuple(dict.fromkeys((*control.SOURCES, Path(__file__).name, "phase412_gpu_admission.py",
                               Path(guard.profile.__file__).name, *guard.profile.SOURCES, *EXTRA)))


def plan(stage, controls, shas):
    proof, descriptors, full = controls
    indices = (0, 1, 6, 7) if stage == "437" else range(8)
    schedule = [full[i] for i in indices]
    check(len(shas) == int(stage)-436 and prior.GPU_CEILING == 15 and digest(HERE / EXTRA[1]) == PROBE_SHA,
          "Control receipt count or host probe differs")
    job = dict(stage=stage, kind="real", workload="installed-renderer-endurance", mode=STAGES[stage],
               density="two-scenes", block=0, seed=20402, gpu_ceiling=15, frames=FRAMES, cases=len(schedule),
               prior_sha256=shas[:], controls=control.coverage.identity(proof), wheel_sha256=control.compact.WHEEL,
               fixture_sha256=control.coverage.identity([spec for _, spec in schedule]),
               observer_sha256=digest(HERE / EXTRA[0]), probe_sha256=PROBE_SHA)
    return job, [descriptors[i] for i in indices], schedule


def validate(data, process, stage, schedule, out):
    total = len(schedule)
    repeats = FRAMES // total
    readings = data["readings"]
    check(data["status"] == "PASS" and data["pid"] == process["cli_pid"] and data["stage"] == stage and
          data["cycles"] == repeats and len(readings) == FRAMES and data["cache_limit_bytes"] == control.CAP and
          all(0 <= data[k]["cache"] <= control.CAP and 0 <= data[k]["active"] <= control.LIMIT-data[k]["cache"]
              for k in ("before", "after")) and
          [x["completed"] for x in data["hosts"]] == list(range(0, FRAMES+1, 128)) and
          all(20 <= x["free_memory_pct"] <= 100 and x["thermal"] for x in data["hosts"]),
          "Incomplete frame count, host monitoring or allocator bounds")
    for i, row in enumerate(readings):
        if stage == "439":
            block, pos = divmod(i, FRAMES//2)
            cycle, within = divmod(pos, 4)
            case = within*2 + block
        else:
            cycle, case = divmod(i, total)
        check(row["case"] == case and row["cycle"] == cycle, "Schedule order changed")
        control.resource(row, schedule[case][1]["signature"])
    for i, (_, spec) in enumerate(schedule):
        folder = out / f"case-{i}"
        file = folder / "preview.png"
        expected = spec["signature"]
        check(prior.read(folder / "receipt.json") == dict(case=i, descriptor_sha256=spec["descriptor_sha256"],
                                                         **expected) and digest(file) == expected["png_sha256"],
              "Published PNG or receipt changed")
        with prior.Image.open(file, formats=("PNG",)) as image:
            check(image.mode == "RGB" and list(image.size) == spec["size"] and
                  sha256(image.tobytes()).hexdigest() == expected["decoded_sha256"], "Decoded renderer frame differs")
    return dict(process=process, frames=len(readings), exact_phase394=True, cases=[s for _, s in schedule],
                allocator_before=data["before"], allocator_after=data["after"],
                peak_live_cache_bytes=max(map(prior.live, readings)), min_free_pct=min(h["free_memory_pct"] for h in data["hosts"]),
                max_interactions=max(row["interactions"] for row in readings), host_checks=len(data["hosts"]))


def summarize(rows, matrix):
    worker, = prior.indexed(rows, matrix).values()
    result = worker["result"]
    check(worker["job"] == matrix[0] and result["frames"] == FRAMES and result["exact_phase394"] and
          result["process"]["lease_inherited"] and result["host_checks"] == 33, "Incomplete installed trial")
    return dict(result=result, installed_wheel_sha256=control.compact.WHEEL, source_image_reads=0, packed_target_reads=0,
                dev_reads=0, final_reads=0)


def chain(controls, paths):
    (first, path), *others = paths
    receipt = prior.read(Path(path))
    proof = controls[0]
    check(digest(Path(path)) == first and receipt["phase"] == "436" and receipt["status"] == "PASS" and
          receipt["proof"] == proof and receipt["identity"] == control.coverage.identity(proof) and
          receipt["source_sha256"] == {s: digest(HERE / s) for s in control.SOURCES}, "Phase 436 proof changed")
    hashes, records = [first], {}
    for (sha, name), stage in zip(others, STAGES):
        job, _, schedule = plan(stage, controls, hashes)
        report, folder, rows = control.archived(Path(name), sha, stage, [job])
        row, = rows
        process, data, out = control.child(folder, row, OBSERVER)
        check(report["matrix"] == summarize(rows, [job]) and
              all(report["manifest"]["scripts"][k] == digest(HERE / k) for k in SOURCES) and
              validate(data, process, stage, schedule, out) == report["matrix"]["result"], "Archived run differs")
        records[stage] = data
        hashes.append(sha)
    return hashes, records


def worker(args):
    fd = lease.require_inherited_lease()
    job = json.loads(args.worker)
    stage = job["stage"]
    directory, name = args.out.parent, prior.label(job)
    try:
        controls = control.controls(Path(os.environ["PHASE400_RESULTS"]))
        expected, descriptors, schedule = plan(stage, controls, job["prior_sha256"])
        site = installed.site_packages(Path(os.environ["PHASE344_WORK"]))
        wheels = prior.read(directory / "wheel_cache_manifest.json")
        check(expected == job and wheels == prior.read(HERE / control.coverage.WHEELS) and not wheels["missing"] and
              all(digest(site / Path(key).name) == digest(HERE / key) for key in (*EXTRA, installed.OBSERVER_SOURCE)),
              "Unexpected renderer job, observer installation or dependency inventory")
        destination = directory / (name + ".fixture")
        destination.mkdir(mode=0o700)
        for index, descriptor in enumerate(descriptors):
            with (destination / f"case-{index}.json").open("xb") as stream:
                stream.write(control.coverage.canonical(descriptor))
        manifest = destination / "schedule.json"
        write_report(manifest, [dict(spec, checkpoint=str(path)) for path, spec in schedule])
        out = directory / (name + ".private")
        with patch.object(installed.installed_v4, "package", control.compact.package):
            process, data = installed.installed_v4.launch(
                directory, name, fd, OBSERVER, [manifest, digest(manifest), out, stage],
                installed.installed_v4.PREVIEW_REQUIRED)
        result = validate(data, process, stage, schedule, out)
        check(lease.require_inherited_lease() == fd and guard.host_guard()["free_memory_pct"] >= 20,
              "Post-launch host or lease check failed")
    finally:
        sleep(4)
    write_report(args.out, dict(status="PASS", job=job, invariants=invariants(), runtime=metadata(),
                 dependency_inventory_sha=prior.hash_inventory(inventory()), result=result,
                 output_checksums={k: process[k] for k in ("stdout_sha256", "stderr_sha256", "origin_sha256")}))
    return 0


def main():
    cli = prior.parser()
    cli.add_argument("--phase", choices=STAGES)
    cli.add_argument("--control", nargs=2, action="append", metavar=("SHA256", "REPORT"), default=[])
    cli.add_argument("--cpu-preflight", action="store_true")
    args = cli.parse_args()
    check(not os.path.lexists(args.out), "Require a new output path")
    if args.worker:
        return worker(args)
    stage = args.phase
    check(stage in STAGES and args.resume_from is None and args.stop_after is None and
          len(args.control) == int(stage)-436, "Expected a fresh trial and one reviewed receipt per predecessor")
    with control.environment() as root:
        controls = control.controls(root)
        hashes, _ = chain(controls, args.control)
        matrix = [plan(stage, controls, hashes)[0]]
        if args.cpu_preflight:
            check("mlx.core" not in sys.modules, "Preflight imported MLX")
            write_report(args.out, dict(status="PASS", phase=stage, jobs=matrix,
                         source_sha256={key: digest(HERE / key) for key in SOURCES},
                         source_image_reads=0, packed_target_reads=0, dev_reads=0, final_reads=0))
            return 0
        rc, cpu, _ = command(["sysctl", "-n", "machdep.cpu.brand_string"], timeout=10)
        check(args.attest_m4 and rc == 0 and cpu.strip() == "Apple M4", "Require Apple M4")
        with (control.compact.installed_environment() as work,
              patch.object(lease, "LEGACY", guard.LEGACY), patch.object(lease, "legacy_pids", guard.campaign_legacy_pids),
              patch.object(prior.admission, "CEILING", 15), patch.object(prior.training_lease, "stable_gate", guard.admission)):
            for key in EXTRA:
                with (installed.site_packages(work) / Path(key).name).open("xb") as stream:
                    stream.write((HERE / key).read_bytes())
            return prior.campaign(args, stage, Path(__file__).name, lambda requested: matrix,
                                  lambda rows, requested: summarize(rows, matrix), SOURCES)


if __name__ == "__main__":
    raise SystemExit(main())
