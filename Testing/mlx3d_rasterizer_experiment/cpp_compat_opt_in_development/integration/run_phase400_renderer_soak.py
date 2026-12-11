"""Qualify mixed-scene corrected preview reuse in one installed Metal process."""
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
from time import sleep
from unittest.mock import patch

import numpy as np
from PIL import Image

import phase191_training_lease as training_lease
import run_phase181_matched_capacity as admission
import run_phase394_renderer_coverage as coverage
from phase138_checkpoint import hash_inventory
from phase140_gpu_lease import require_inherited_lease
from phase147_evidence import indexed
from qualification_common import (HERE, command, digest, invariants, inventory, memory_pressure_gate, metadata,
                                  write_report)
from run_phase140_143 import label
from run_phase164_dense import parser
from run_phase231_foundation import campaign
from run_phase297_replay import check
from run_phase334_kitchen_final import GPU_CEILING, shared_admission
from run_phase337_prepared_process_restart import read

STAGE = "400"
OBSERVER = "phase400_observe_renderer"
CONTRACT = "phase291_320/PHASE400_RENDERER_SOAK_CONTRACT.md"
REPORT = "phase394-renderer-native-20261211-223514.json"
REPORT_SHA = "c18901a7fe088556e20cfcfc73d4d66533cd6acfaa4480c57769e54adcee5739"
SELECTION = (("kitchen", 0), ("room", 0), ("kitchen", 3), ("room", 3))
SIGNATURE = ("frame_sha256", "decoded_sha256", "interactions")
CYCLES = 256
WINDOWS = ((0, 1), (1, 64), (64, 128), (128, 192), (192, CYCLES))
SOURCES = (*coverage.SOURCES, "run_phase394_renderer_coverage.py", CONTRACT, f"phase291_320/{OBSERVER}.py")


def parent(root):
    path = root / REPORT
    data = coverage.read_verified(path, REPORT_SHA, 32 * 2**20)
    expected = [(scene, mode) for scene in ("kitchen", "room") for mode in ("source", "installed")]
    check(data["phase"] == "394" and data["status"] == "PASS" and data["executed_verified"] == 4
          and data["matrix"]["installed_wheel_sha256"] == coverage.compact.WHEEL
          and data["matrix"]["exact_source_installed"] and data["matrix"]["exact_historical_anchors"]
          and [x["event"] for x in data["lock_events"]] == ["acquired", "owner_closed"], "Phase 394 parent differs")
    directory = path.with_name(path.stem + "_artifacts")
    matrix = {}
    with patch.object(admission, "CEILING", GPU_CEILING):
        for row, (scene, mode) in zip(data["workers"], expected, strict=True):
            job = row["result"]["job"]
            check((job["scene"], job["mode"]) == (scene, mode)
                  and admission.verify(directory, row["name"], job, data["manifest"])
                  == (row["checkpoint"], row["result"]), "Phase 394 worker provenance differs")
            matrix[scene, mode] = row["result"]["result"]
    return matrix


def fixture(root):
    matrix = parent(root)
    inputs = {scene: coverage.fixture(scene, root) for scene in ("kitchen", "room")}
    descriptors, schedule = [], []
    for scene, index in SELECTION:
        checkpoint, cases, proof = inputs[scene]
        source, installed = (matrix[scene, mode] for mode in ("source", "installed"))
        check(source["fixture"] == installed["fixture"] == proof and source["signatures"] == installed["signatures"],
              "Soak input must preserve the actual Phase 394 fixture and exact outputs")
        spec = proof["cases"][index]
        data = dict(scene=scene, phase394_case=spec["name"], camera=spec["camera"], size=spec["size"],
                    checkpoint_sha256=proof["checkpoint_sha256"], descriptor_sha256=spec["descriptor_sha256"],
                    signature=installed["signatures"][spec["name"]])
        descriptors.append(cases[index])
        schedule.append((checkpoint, data))
    return descriptors, schedule


def jobs(stage):
    check(stage == STAGE and GPU_CEILING == 15, "Unexpected qualification stage or admission threshold")
    coverage.compact.wheel()
    _, schedule = fixture(Path(os.environ["PHASE400_RESULTS"]))
    return [dict(stage=stage, kind="real", workload="installed-renderer-soak", mode="mixed-scenes", density="two-scenes",
                 block=0, seed=20402, gpu_ceiling=GPU_CEILING, cases=4, cycles=CYCLES,
                 phase394_report_sha256=REPORT_SHA, wheel_sha256=coverage.compact.WHEEL,
                 fixture_sha256=coverage.identity([x for _, x in schedule]),
                 observer_sha256=digest(HERE / f"phase291_320/{OBSERVER}.py"))]


def live(row):
    return row["memory"]["active_bytes"] + row["memory"]["cache_bytes"]


def window_summary(readings):
    groups = []
    for start, end in WINDOWS:
        rows = readings[start * 4:end * 4]
        by_case = []
        for index in range(4):
            current = rows[index::4]
            ms = [row["seconds"] * 1000 for row in current]
            by_case.append(dict(case=index, samples=len(ms), p50_ms=float(np.median(ms)),
                                p95_ms=float(np.quantile(ms, .95)), peak_live_cache_bytes=max(map(live, current))))
        groups.append(dict(cycles=[start, end], frames=len(rows), peak_live_cache_bytes=max(map(live, rows)),
                           peak_cache_bytes=max(row["memory"]["cache_bytes"] for row in rows), cases=by_case))
    return groups


def verify_render(data, process, schedule, out):
    cap = 6 * 2**30
    check(data["status"] == "PASS" and data["pid"] == process["cli_pid"] and data["cycles"] == CYCLES
          and data["cache_limit_bytes"] == cap and len(data["readings"]) == 4 * CYCLES
          and all(data[when]["active"] + data[when]["cache"] <= 13 * 2**30 for when in ("before", "after")),
          "Soak worker, count, cache or process boundary differs")
    for ordinal, reading in enumerate(data["readings"]):
        cycle, case = divmod(ordinal, 4)
        expect = schedule[case][1]["signature"]
        check(reading["cycle"] == cycle and reading["case"] == case
              and all(reading[k] == expect[k] for k in SIGNATURE) and reading["device"] == "Apple M4"
              and 0 < reading["interactions"] <= 2_000_000 and live(reading) <= 13 * 2**30
              and reading["memory"]["cache_bytes"] <= cap
              and np.isfinite(reading["seconds"]) and reading["seconds"] > 0, "Soak sample or resource bound differs")
    for index, (_, spec) in enumerate(schedule):
        case = out / f"case-{index}"
        png = case / "preview.png"
        expected = spec["signature"]
        check(read(case / "receipt.json") == dict(case=index, descriptor_sha256=spec["descriptor_sha256"], **expected)
              and digest(png) == expected["png_sha256"], "First PNG receipt or bytes differ")
        with Image.open(png, formats=("PNG",)) as image:
            check(image.mode == "RGB" and list(image.size) == spec["size"]
                  and sha256(image.tobytes()).hexdigest() == expected["decoded_sha256"], "Soak PNG decode differs")
    return window_summary(data["readings"])


def worker(args):
    fd = require_inherited_lease()
    job = json.loads(args.worker)
    check(job in jobs(STAGE) and read(args.out.parent / "wheel_cache_manifest.json") == read(HERE / coverage.WHEELS),
          "Soak worker or offline dependencies differ")
    observer = coverage.installed.site_packages(Path(os.environ["PHASE344_WORK"])) / f"{OBSERVER}.py"
    check(digest(observer) == job["observer_sha256"], "Installed soak observer differs")
    descriptors, schedule = fixture(Path(os.environ["PHASE400_RESULTS"]))
    directory, name = args.out.parent, label(job)
    fixture_dir = directory / (name + ".fixture")
    fixture_dir.mkdir(mode=0o700)
    for index, descriptor in enumerate(descriptors):
        with (fixture_dir / f"case-{index}.json").open("xb") as stream:
            stream.write(coverage.canonical(descriptor))
    manifest = fixture_dir / "schedule.json"
    write_report(manifest, [dict(spec, checkpoint=str(path)) for path, spec in schedule])
    out = directory / (name + ".private")
    try:
        with patch.object(coverage.installed.installed_v4, "package", coverage.compact.package):
            process, data = coverage.installed.installed_v4.launch(
                directory, name, fd, OBSERVER, [manifest, digest(manifest), out],
                coverage.installed.installed_v4.PREVIEW_REQUIRED)
        windows = verify_render(data, process, schedule, out)
        free = memory_pressure_gate()
        rc, thermal, _ = command(["pmset", "-g", "therm"], timeout=10)
        check(not rc and thermal.strip() and not any(term in thermal.lower() for term in ("critical", "severe"))
              and require_inherited_lease() == fd, "Soak post-run thermal or lease check failed")
    finally:
        sleep(4)
    result = dict(process=process, cases=[x for _, x in schedule], cycles=CYCLES, frames=4 * CYCLES,
                  exact_phase394=True, windows=windows, ending_free_pct=free, ending_thermal=thermal.strip(),
                  allocator_before=data["before"], allocator_after=data["after"])
    write_report(args.out, dict(status="PASS", job=job, invariants=invariants(), runtime=metadata(),
                                dependency_inventory_sha=hash_inventory(inventory()), result=result,
                                output_checksums={k: process[k] for k in ("stdout_sha256", "stderr_sha256", "origin_sha256")}))
    return 0


def summarize(rows, stage):
    records = indexed(rows, jobs(stage))
    record, = records.values()
    result = record["result"]
    check(result["exact_phase394"] and result["frames"] == 1024 and result["process"]["lease_inherited"],
          "No complete installed soak")
    return dict(installed_wheel_sha256=coverage.compact.WHEEL, exact_phase394=True, result=result,
                source_image_reads=0, dev_reads=0, final_reads=0)


def main():
    cli = parser()
    cli.add_argument("--cpu-preflight", action="store_true")
    args = cli.parse_args()
    if args.worker:
        return worker(args)
    check(args.resume_from is None and args.stop_after is None, "Require one fresh whole soak")
    root = Path(os.environ.get("PHASE400_RESULTS", coverage.RESULTS)).resolve(strict=True)
    wheel = os.environ.get("PHASE390_WHEEL", str(coverage.default_wheel(root)))
    with patch.dict(os.environ, {"PHASE400_RESULTS": str(root), "PHASE390_WHEEL": wheel}):
        if args.cpu_preflight:
            _, schedule = fixture(root)
            write_report(args.out, dict(status="PASS", phase=STAGE, jobs=jobs(STAGE),
                                       cases=[item for _, item in schedule],
                                       native_mlx_imported=any(m.startswith("mlx.") for m in sys.modules),
                                       source_image_reads=0, dev_reads=0, final_reads=0))
            return 0
        rc, cpu, _ = command(["sysctl", "-n", "machdep.cpu.brand_string"], timeout=10)
        check(args.attest_m4 and rc == 0 and cpu.strip() == "Apple M4", "Require the verified Apple M4 host")
        with (coverage.compact.installed_environment() as work, patch.object(admission, "CEILING", GPU_CEILING),
              patch.object(training_lease, "stable_gate", shared_admission)):
            observer = coverage.installed.site_packages(work) / f"{OBSERVER}.py"
            with observer.open("xb") as stream:
                stream.write((HERE / "phase291_320" / observer.name).read_bytes())
            return campaign(args, STAGE, Path(__file__).name, jobs, summarize, tuple(dict.fromkeys(SOURCES)))


if __name__ == "__main__":
    sys.exit(main())
