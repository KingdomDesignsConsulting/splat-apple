"""Authenticate the eight original corrected previews and 1,024 installed frames on CPU."""

from contextlib import contextmanager
from copy import deepcopy
import os
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

import phase388_cold_restart as recovery
import run_phase400_renderer_soak as prior
from qualification_common import HERE, digest, write_report
from run_phase297_replay import check

coverage = prior.coverage
compact = coverage.compact
installed = coverage.installed
P400 = "phase400-renderer-soak-native-20261211-224452.json"
P400_SHA = "c924aeca24badfe18783d4e2ef7685d6a982172ac15843f539cdb16978e5e2f4"
CONTRACT = "phase291_320/PHASE436_440_RENDERER_CONTRACT.md"
SOURCES = tuple(dict.fromkeys((Path(__file__).name, CONTRACT, Path(prior.__file__).name,
                              *prior.SOURCES, *recovery.SOURCES)))
CAP = 6 * 2**30
LIMIT = 13 * 2**30
INTERACTIONS = 2_000_000
ALL = tuple((scene, i) for i in range(4) for scene in ("kitchen", "room"))


@contextmanager
def environment():
    root = Path(os.environ.get("PHASE400_RESULTS", coverage.RESULTS)).resolve(strict=True)
    wheel = os.environ.get("PHASE390_WHEEL", str(coverage.default_wheel(root)))
    with patch.dict(os.environ, PHASE400_RESULTS=str(root), PHASE394_RESULTS=str(root), PHASE390_WHEEL=wheel):
        yield root


def archived(path, sha, stage, jobs):
    with patch.dict(os.environ, PHASE436_ARCHIVE=str(path)):
        report, folder = recovery.archived_supervisor("PHASE436_ARCHIVE", sha, stage, len(jobs))
    rows = recovery.authenticated_workers(report, folder, lambda job: job in jobs)
    check([r["result"]["job"] for r in rows] == report["manifest"]["jobs"] == jobs and
          all(digest(HERE / key) == value for key, value in report["manifest"]["scripts"].items()) and
          report["lock_events"][-1]["event"] == "owner_closed" and
          all(row["result"]["dependency_inventory_sha"] == report["runtime_dependency_sha256"] for row in rows),
          "Archived source, dependency, worker or lock evidence differs")
    return report, folder, rows


def child(folder, row, observer=None):
    name = row["name"]
    process = row["result"]["result"]["process"]
    stdout = folder / f"{name}.stdout.json"
    check(process["returncode"] == 0 and process["lease_inherited"] and 0 < process["wall_seconds"] <= 240 and
          digest(stdout) == process["stdout_sha256"] and
          digest(folder / f"{name}.stderr.log") == process["stderr_sha256"], "Child execution changed")
    if observer:
        path = folder / f"{name}.origin.json"
        cpu = installed.installed_v4.earlier.prior.cpu
        with patch.object(cpu, "package", compact.package):
            check(digest(path) == process["origin_sha256"] and
                  cpu.verify_origin(path, observer, installed.installed_v4.PREVIEW_REQUIRED) == process["origin"],
                  "Installed origin evidence differs")
    data = prior.read(stdout)
    check(data["status"] == "PASS" and data["pid"] == process["cli_pid"], "Renderer child identity differs")
    return process, data, folder / f"{name}.private"


def resource(row, expected):
    memory = row["memory"]
    check(all(row[k] == expected[k] for k in prior.SIGNATURE) and row["device"] == "Apple M4" and
          0 < row["interactions"] <= INTERACTIONS and np.isfinite(row["seconds"]) and row["seconds"] > 0 and
          0 <= memory["active_bytes"] <= memory["peak_bytes"] and 0 <= memory["cache_bytes"] <= CAP and
          prior.live(row) <= LIMIT, "Invalid frame identity, timing or resources")


def negatives(first):
    passed = []
    for key, value in (("frame_sha256", "0"*64), ("decoded_sha256", "0"*64), ("interactions", INTERACTIONS+1),
                       ("cache_bytes", CAP+1), ("active_bytes", LIMIT), ("seconds", float("nan"))):
        row = deepcopy(first)
        expected = {k: first[k] for k in prior.SIGNATURE}
        if key in row["memory"]:
            row["memory"][key] = value
            if key == "active_bytes":
                row["memory"]["peak_bytes"] = value
        else:
            row[key] = value
            if key == "interactions":
                expected[key] = value
        try:
            resource(row, expected)
        except (AssertionError, ValueError, RuntimeError):
            passed.append(key)
        else:
            raise ValueError(f"Negative control accepted {key}")
    return passed


def controls(root):
    wheel = compact.wheel()
    before, folder, workers = archived(root / prior.REPORT, prior.REPORT_SHA, "394", coverage.jobs("394"))
    check(coverage.summarize(workers, "394") == before["matrix"], "Phase 394 matrix changed")
    for row in workers:
        job = row["result"]["job"]
        saved = row["result"]["result"]
        process, data, private = child(folder, row, coverage.OBSERVER if job["mode"] == "installed" else None)
        fixture = coverage.fixture(job["scene"], root)[2]
        check(saved["fixture"] == fixture and
              coverage.verify_render(job, process, data, fixture, private) == (saved["signatures"], saved["timing"]),
              "Historical Phase 394 frames or provenance changed")
        for reading in data["readings"]:
            resource(reading, saved["signatures"][reading["case"]])
    previous, folder, workers = archived(root / P400, P400_SHA, "400", prior.jobs("400"))
    row, = workers
    process, data, private = child(folder, row, prior.OBSERVER)
    saved = row["result"]["result"]
    _, schedule = prior.fixture(root)
    check(previous["matrix"] == prior.summarize(workers, "400") and
          saved["cases"] == [case for _, case in schedule] and
          prior.verify_render(data, process, schedule, private) == saved["windows"],
          "Original installed schedule or readings changed")
    for reading in data["readings"]:
        resource(reading, saved["cases"][reading["case"]]["signature"])
    with patch.object(prior, "SELECTION", ALL):
        descriptors, full = prior.fixture(root)
    check(len({spec["descriptor_sha256"] for _, spec in full}) == 8 and
          all(coverage.identity(descriptor) == spec["descriptor_sha256"] and
              descriptor["camera"]["role"] == "train" and digest(checkpoint) == spec["checkpoint_sha256"]
              for descriptor, (checkpoint, spec) in zip(descriptors, full, strict=True)) and
          [full[i] for i in (0, 1, 6, 7)] == schedule, "Camera, checkpoint or order drift")
    proof = dict(phase394=prior.REPORT_SHA, phase400=P400_SHA, wheel_sha256=digest(wheel),
                 all_cases=[case for _, case in full], verified_frames=8+264+1024,
                 rejected=negatives(data["readings"][0]), interaction_cap=INTERACTIONS,
                 cache_limit_bytes=CAP, live_cache_limit_bytes=LIMIT)
    return proof, descriptors, full


def main():
    import argparse
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    check(not os.path.lexists(args.out), "Require fresh CPU report")
    with environment() as root:
        proof = controls(root)[0]
        check("mlx.core" not in sys.modules, "Native MLX imported")
        write_report(args.out, dict(phase="436", status="PASS", proof=proof, identity=coverage.identity(proof),
                                   source_sha256={key: digest(HERE / key) for key in SOURCES},
                                   source_image_reads=0, packed_target_reads=0, dev_reads=0, final_reads=0))


if __name__ == "__main__":
    main()
