"""Run and verify exact Kitchen archives on the second seeded configuration."""

from contextlib import contextmanager
from hashlib import sha256
import os
from pathlib import Path
from struct import pack
from unittest.mock import patch

import phase392_kitchen_training as first
from phase140_gpu_lease import require_inherited_lease
from qualification_common import HERE, digest
from run_phase140_143 import label
from run_phase297_replay import check
from run_phase337_prepared_process_restart import child, read

STAGE = "393"
WORKLOAD = "kitchen-second-seed-archive"
SEED = 20403
P392_SCORE_SHA = "df1203456b52d42b4a37f0c28b3cce9c8a7595a940f89e77426887c1a859dc01"
P392_TRAIN_SHA = "a5d20273063947347bd107387c3c2b3ab65acba985893eadea26aeb5abab7ea1"
MODULE = (
    "Testing.mlx3d_rasterizer_experiment.cpp_compat_opt_in_development.integration."
    "phase291_320.phase393_observe_kitchen_archive"
)
SOURCES = tuple(dict.fromkeys(("phase393_kitchen_training.py", "phase291_320/phase393_observe_kitchen_archive.py",
                             "prepare_phase393_kitchen_seed.py", "run_phase392_kitchen_training.py",
                             "run_phase392_kitchen_dev_score.py", *first.SOURCES)))
kitchen = first.kitchen
recovery = first.sustained.recovery
read_phase392_archive = first.read_archive


def fixture():
    from prepare_phase393_kitchen_seed import inputs

    folder = Path(os.environ["PHASE393_KITCHEN_SEED"]).resolve(strict=True)
    expected = os.environ["PHASE393_KITCHEN_SEED_SHA256"]
    descriptor, storage, spec, receipt = inputs(folder, expected)
    check(spec["seed"] == receipt["seed"] == SEED and spec["version"] == 4 and spec["size"] == [640, 480] and
          spec["backend"] == kitchen.BACKEND and spec["prepared_sha256"] == receipt["prepared_sha256"] and
          len(spec["views"]) == 255 and sorted(spec["sampler_order"]) == list(range(255)) and
          all(row["role"] == "train" for row in spec["views"]), "Unexpected Phase393 seed, role or fixture binding")
    return descriptor, storage, spec, receipt, expected


@contextmanager
def bound_kitchen(descriptor, storage, spec, receipt):
    """Bind historical reusable serialization and CLI code only inside this process."""
    with (patch.object(kitchen, "V4", receipt["descriptor_sha256"]),
          patch.object(kitchen, "STORE", receipt["prepared_sha256"]),
          patch.object(kitchen, "inputs", return_value=(descriptor, storage, spec))):
        yield


def prior_quality():
    report, path = recovery.archived_supervisor("PHASE393_P392_SCORE_REPORT", P392_SCORE_SHA, "392", 1)
    row, = recovery.authenticated_workers(report, path, lambda job: job["training_report_sha256"] == P392_TRAIN_SHA)
    job, score = row["result"]["job"], row["result"]["result"]
    check(job["seed"] == 20402 and score == report["matrix"] and score["quality"]["speed_gate"] and
          score["quality"]["disposition"] == "PASS" and score["unique_checkpoints"] == len(first.STEPS) - 1 and
          score["training_target_reads"] == 0 and score["final_image_reads"] == 0 and
          digest(HERE / recovery.screening.CANDIDATE) == recovery.CANDIDATE_SHA,
          "Frozen first-seed quality result or compact loss source differs")
    return job


def jobs():
    previous = prior_quality()
    descriptor, storage, spec, receipt, fixture_sha = fixture()
    with bound_kitchen(descriptor, storage, spec, receipt):
        initial = first.initial_state(descriptor, storage)
    check(receipt["descriptor_sha256"] != previous["descriptor_sha256"] and
          initial["state_sha256"] != previous["initial_state_sha256"], "Second initialization repeats the first seed")
    matrix = []
    for pair, order in enumerate(first.ORDERS, start=1):
        for position, route in enumerate(order):
            matrix.append(dict(stage=STAGE, kind="real", workload=WORKLOAD, mode=f"p{pair}-{route}", scene="kitchen",
                               density="4096x640x480", block=len(matrix), pair=pair, position=position, route=route,
                               start=0, end=kitchen.LIMIT, seed=SEED, gpu_ceiling=kitchen.GPU_CEILING,
                               descriptor_sha256=receipt["descriptor_sha256"], prepared_sha256=receipt["prepared_sha256"],
                               geometry_sha256=receipt["geometry_sha256"], sampler_sha256=receipt["sampler_sha256"],
                               target_index_sha256=receipt["target_index_sha256"], fixture_receipt_sha256=fixture_sha,
                               phase331_worker_sha256=receipt["phase331_worker_sha256"],
                               initial_state_sha256=initial["state_sha256"], phase392_score_report_sha256=P392_SCORE_SHA,
                               candidate_sha256=recovery.CANDIDATE_SHA))
    return matrix


def read_archive(directory, job, initial):
    path = directory / "archive.json"
    value = read(path)
    check(value["phase"] == 393 and value["fixture_receipt_sha256"] == job["fixture_receipt_sha256"],
          "Archived second-seed phase or fixture binding differs")

    def compatible_read(candidate):
        if candidate == path:
            # Only the envelope version differs from the frozen archive codec.
            return dict(value, phase=392)
        return read(candidate)

    with patch.object(first, "read", compatible_read):
        read_phase392_archive(directory, job, initial)
    return value


def execute(directory, job, fd):
    matrix = jobs()
    check(job in matrix and require_inherited_lease() == fd, "Unexpected second-seed native worker")
    descriptor, storage, spec, fixture_receipt, _ = fixture()
    directory = Path(directory)
    name = label(job)
    out = directory / f"{name}.private"
    archive_dir = directory / f"{name}.archive"
    telemetry_path = directory / f"{name}.telemetry.json"
    with bound_kitchen(descriptor, storage, spec, fixture_receipt):
        arguments = [*kitchen.base_args(descriptor, storage), "--out", str(out), "--steps", str(kitchen.LIMIT),
                     "--preview-camera", kitchen.CAMERA]
        process = child(directory, name, fd, MODULE, [job["route"], str(archive_dir), str(telemetry_path), "--", *arguments])
        identity = kitchen.checkpoint_identity(kitchen.V4)
        receipt, _, _ = kitchen.read_training(out, spec, identity, 0, kitchen.LIMIT, None, process["wall_seconds"])
        telemetry = read(telemetry_path)
        initial = first.initial_state(descriptor, storage)
        archive = read_archive(archive_dir, job, initial)
        endpoint = archive_dir / archive["rows"][-1]["checkpoint"]
        samples = [(0, "before"), *((step, "periodic") for step in range(120, kitchen.LIMIT + 1, 120)),
                   (kitchen.LIMIT, "after")]
        check(receipt == read(directory / f"{name}.stdout.json") and telemetry["pid"] == process["cli_pid"] and
              telemetry["route"] == job["route"] and telemetry["view_indices"] == receipt["view_indices"] and
              telemetry["cache_limit_bytes"] == telemetry["ending_cache_limit_bytes"] == 6 * 2**30 and
              [(row["step"], row["point"]) for row in telemetry["resources"]] == samples and
              all(row["allocator"]["active"] + row["allocator"]["cache"] <= 13 * 2**30 and
                  (row["point"] == "periodic" or row["free_pct"] >= 20) for row in telemetry["resources"]) and
              archive["filter_setup_ns"] == telemetry["filter_setup_ns"] and
              (archive["filter_setup_ns"] > 0) == (job["route"] == "loss-three") and
              telemetry["persistent_filter_bytes"] == (264 if job["route"] == "loss-three" else 0) and
              archive["training_seconds"] == receipt["training_seconds"] + telemetry["filter_setup_ns"] / 1e9 and
              archive["training_seconds"] + archive["archive_capture_excluded_seconds"] <= process["wall_seconds"] and
              endpoint.read_bytes() == (out / "model.splat").read_bytes() and require_inherited_lease() == fd,
              "Second seeded trajectory lost its receipt, exact snapshots or clock")
        comparisons = []
        if job["block"]:
            with patch.object(first, "read_archive", read_archive):
                base, base_archive = first.first_archive(directory, matrix[0], initial)
            comparisons = first.compare_archives(base, base_archive, archive_dir, archive, identity)
    endpoint_fields = first.sustained.ENDPOINT
    actual = {key: receipt[key] for key in endpoint_fields if key != "last_loss_sha256"}
    actual["last_loss_sha256"] = sha256(pack("<f", receipt["last_loss"])).hexdigest()
    return dict(**process, **actual, block=job["block"], pair=job["pair"], position=job["position"], route=job["route"],
                archive_directory=archive_dir.name, archive_sha256=digest(archive_dir / "archive.json"),
                rows=archive["rows"], training_seconds=archive["training_seconds"], filter_setup_ns=archive["filter_setup_ns"],
                archive_capture_excluded_seconds=archive["archive_capture_excluded_seconds"],
                fresh_second_seed=True, comparisons_to_first=comparisons, telemetry=telemetry,
                telemetry_sha256=digest(telemetry_path), receipt_sha256=digest(out / "receipt.json"),
                development_reads=0, final_reads=0)


def summarize(results):
    check(len(results) == 6 and [row["block"] for row in results] == list(range(6)) and
          len({row[k] for row in results for k in ("cli_pid", "worker_pid")}) == 12 and
          all(row["lease_inherited"] and row["returncode"] == 0 and row["fresh_second_seed"] for row in results),
          "Expected all six fresh second-seed native workers")
    baseline = results[0]
    for pair, order in enumerate(first.ORDERS, start=1):
        arms = [row for row in results if row["pair"] == pair]
        check(tuple(row["route"] for row in arms) == order and [row["position"] for row in arms] == [0, 1],
              "Second-seed route order is not AB/BA/AB")
    exact = all(len(row["comparisons_to_first"]) == len(first.STEPS) and
                all(value["exact"] for value in row["comparisons_to_first"]) and
                all(row[key] == baseline[key] for key in first.sustained.ENDPOINT) and
                all(row["telemetry"][key] == baseline["telemetry"][key] for key in
                    ("view_indices", "pullback_steps", "active_steps")) for row in results[1:])
    return dict(scene="kitchen", seed=SEED, exact_gate=exact, workers=results, captured_steps=list(first.STEPS),
                fresh_pairs=len(first.ORDERS), route_order=[list(order) for order in first.ORDERS],
                baseline_archive_sha256=baseline["archive_sha256"],
                performance_scope="Matched second seeded configuration. Development scoring is separate.",
                development_reads=0, final_reads=0)
