"""Bind and verify the six fresh Kitchen training archives for Phase 392."""

from hashlib import sha256
import math
from pathlib import Path
from struct import pack
from unittest.mock import patch

import phase389_paired_loss_training as sustained
import run_phase181_matched_capacity as admission
import run_phase332_kitchen_archive_replay as archive_clock
import run_phase376_directional_full_budget as kitchen
from phase140_gpu_lease import require_inherited_lease
from qualification_common import HERE, digest
from run_phase140_143 import label
from run_phase297_replay import check
from run_phase337_prepared_process_restart import child, read

STAGE = "392"
WORKLOAD = "kitchen-training-archive"
ROUTES = sustained.ROUTES
ORDERS = (ROUTES, ROUTES[::-1], ROUTES)
STEPS = tuple(range(0, kitchen.LIMIT + 1, 60))
P389_SHA = "9d1d349f41c14c1ca142232c4f3e07c7cdf235c3a898732bc9b0bf4ee9661e85"
MODULE = (
    "Testing.mlx3d_rasterizer_experiment.cpp_compat_opt_in_development.integration."
    "phase291_320.phase392_observe_kitchen_archive"
)
SOURCES = tuple(dict.fromkeys(("phase392_kitchen_training.py", "phase291_320/phase392_observe_kitchen_archive.py",
                              "run_phase332_kitchen_archive_replay.py", "run_phase389_paired_loss_training.py",
                              *sustained.SOURCES)))


def binding():
    descriptor, storage, spec = kitchen.inputs()
    path, control = sustained.kitchen_control(spec)
    report, directory = sustained.recovery.archived_supervisor("PHASE392_P389_REPORT", P389_SHA, "389", 8)
    workers = sustained.recovery.authenticated_workers(report, directory, lambda job: job["workload"] == sustained.WORKLOAD)
    verified = sustained.summarize([row["result"]["result"] for row in workers])
    check(verified == report["matrix"] and all(verified[key] for key in ("exact_gate", "jitter_gate", "cost_gate")) and
          all(digest(HERE / name) == report["manifest"]["scripts"][name] for name in sustained.SOURCES),
          "Frozen Phase 389 performance or source binding differs")
    expected = [row["result"]["job"] for row in workers if row["result"]["job"]["scene"] == "kitchen"]
    check(len(expected) == 4 and all(job["descriptor_sha256"] == kitchen.V4 and job["prepared_sha256"] == kitchen.STORE and
          job["control_checkpoint_sha256"] == control["checkpoint_sha256"] and
          job["phase387_candidate_sha256"] == sustained.recovery.CANDIDATE_SHA and job["end"] == kitchen.LIMIT
          for job in expected), "Phase 389 did not exercise the frozen Kitchen states and candidate")
    return descriptor, storage, spec, path, control


def initial_state(descriptor, storage):
    """Read only the five authenticated initialization fields, never target pixels."""
    import numpy as np
    from mlx_gs.prepared_train_streamed import open_prepared

    with open_prepared(descriptor, kitchen.V4, storage) as (_, arrays):
        tensors = [arrays[field] for field in kitchen.codec.FIELDS]
        params = {name: sha256(value.tobytes()).hexdigest()
                  for name, value in zip(kitchen.codec.FIELDS, tensors, strict=True)}
        state = archive_clock.digest_arrays(np, tensors)
    return dict(step=0, checkpoint=None, checkpoint_sha256=None, parameter_sha256=params,
                tensor_count=5, state_sha256=state)


def jobs():
    descriptor, storage, spec, _, control = binding()
    initial = initial_state(descriptor, storage)
    geometry = read(storage / "manifest.json")["geometry_sha256"]
    matrix = []
    for pair, order in enumerate(ORDERS, start=1):
        for position, route in enumerate(order):
            matrix.append(dict(stage=STAGE, kind="real", workload=WORKLOAD, mode=f"p{pair}-{route}", scene="kitchen",
                               density="4096x640x480", block=len(matrix), pair=pair, position=position, route=route,
                               start=0, end=kitchen.LIMIT, seed=spec["seed"], gpu_ceiling=kitchen.GPU_CEILING,
                               descriptor_sha256=kitchen.V4, prepared_sha256=kitchen.STORE, geometry_sha256=geometry,
                               initial_state_sha256=initial["state_sha256"], phase389_report_sha256=P389_SHA,
                               control_checkpoint_sha256=control["checkpoint_sha256"],
                               candidate_sha256=sustained.recovery.CANDIDATE_SHA))
    return matrix


def read_archive(directory, job, initial):
    import numpy as np

    payload = read(directory / "archive.json")
    rows = payload["rows"]
    identity = kitchen.checkpoint_identity(kitchen.V4)
    check(payload["phase"] == 392 and payload["scene"] == "kitchen" and payload["route"] == job["route"] and
          payload["identity"] == identity and payload["descriptor_sha256"] == job["descriptor_sha256"] and
          payload["prepared_sha256"] == job["prepared_sha256"] and payload["geometry_sha256"] == job["geometry_sha256"] and
          payload["seed"] == job["seed"] and payload["training_reads"] == kitchen.LIMIT and
          payload["development_reads"] == payload["final_reads"] == 0 and
          tuple(row["step"] for row in rows) == STEPS and {key: rows[0][key] for key in initial} == initial and
          all(math.isfinite(row["observed_seconds"]) and row["observed_seconds"] > 0 for row in rows) and
          all(a["observed_seconds"] < b["observed_seconds"] for a, b in zip(rows[:-1], rows[1:], strict=True)) and
          rows[-1]["observed_seconds"] <= payload["training_seconds"] and payload["archive_capture_excluded_seconds"] > 0,
          "Kitchen archive scope, initialization or clock differs")
    for row in rows[1:]:
        step = row["step"]
        expected = f"checkpoints/step-{step:04d}.splat"
        path = directory / expected
        check(row["checkpoint"] == expected and path.is_file() and not path.is_symlink() and
              digest(path) == row["checkpoint_sha256"], "Missing or changed Kitchen snapshot")
        header, arrays = kitchen.codec.load(path, identity)
        check(header["steps"] == step and header["runtime"]["seed"] == job["seed"] and
              len(arrays) == row["tensor_count"] == 19 and archive_clock.checkpoint_state(np, arrays, step) == row["state_sha256"],
              "Kitchen snapshot tensor evidence differs")
    return payload


def first_archive(directory, first_job, initial):
    name = label(first_job)
    manifest = read(directory / "manifest.json")
    with patch.object(admission, "CEILING", kitchen.GPU_CEILING):
        saved = admission.verify(directory, name, first_job, manifest)
    check(saved is not None and Path(saved[0]["original"]).resolve(strict=True) == directory.resolve(strict=True),
          "Missing fresh v4 archive baseline")
    result = saved[1]["result"]
    folder = directory / f"{name}.archive"
    check(result["archive_directory"] == folder.name and digest(folder / "archive.json") == result["archive_sha256"],
          "Original v4 archive manifest differs")
    return folder, read_archive(folder, first_job, initial)


def compare_archives(first_dir, first, candidate_dir, candidate, identity):
    verdicts = []
    for left, right in zip(first["rows"], candidate["rows"], strict=True):
        step = left["step"]
        check(step == right["step"], "Kitchen snapshot step pairing differs")
        if step == 0:
            verdicts.append(dict(step=step, exact=left["parameter_sha256"] == right["parameter_sha256"], tensor_count=5))
            continue
        before, after = first_dir / left["checkpoint"], candidate_dir / right["checkpoint"]
        base_header, base = kitchen.codec.load(before, identity)
        header, current = kitchen.codec.load(after, identity)
        exact = (before.read_bytes() == after.read_bytes() and base_header == header and len(current) == len(base) == 19 and
                 current.keys() == base.keys() and all(value.tobytes() == base[key].tobytes() for key, value in current.items()))
        verdicts.append(dict(step=step, exact=exact, tensor_count=19))
    return verdicts


def execute(directory, job, fd):
    matrix = jobs()
    check(job in matrix and require_inherited_lease() == fd, "Unexpected Kitchen archive worker")
    descriptor, storage, spec, reference, control = binding()
    directory = Path(directory)
    name = label(job)
    out = directory / f"{name}.private"
    archive_dir = directory / f"{name}.archive"
    trace_path = directory / f"{name}.telemetry.json"
    train_args = [*kitchen.base_args(descriptor, storage), "--out", str(out), "--steps", str(kitchen.LIMIT),
                  "--preview-camera", kitchen.CAMERA]
    process = child(directory, name, fd, MODULE, [job["route"], str(archive_dir), str(trace_path), "--", *train_args])
    identity = kitchen.checkpoint_identity(kitchen.V4)
    receipt, header, arrays = kitchen.read_training(out, spec, identity, 0, kitchen.LIMIT, None, process["wall_seconds"])
    trace = read(trace_path)
    initial = initial_state(descriptor, storage)
    archive = read_archive(archive_dir, job, initial)
    control_state = sustained.same_state(reference, out, header, arrays, identity)
    endpoint = archive_dir / archive["rows"][-1]["checkpoint"]
    resource_points = [(0, "before"), *((step, "periodic") for step in range(120, kitchen.LIMIT + 1, 120)),
                       (kitchen.LIMIT, "after")]
    check(receipt == read(directory / f"{name}.stdout.json") and trace["pid"] == process["cli_pid"] and
          trace["route"] == job["route"] and trace["view_indices"] == receipt["view_indices"] and
          trace["active_steps"] == control["active_steps"] and
          trace["cache_limit_bytes"] == trace["ending_cache_limit_bytes"] == 6 * 2**30 and
          [(row["step"], row["point"]) for row in trace["resources"]] == resource_points and
          all(row["allocator"]["active"] + row["allocator"]["cache"] <= 13 * 2**30 and
              (row["point"] == "periodic" or row["free_pct"] >= 20) for row in trace["resources"]) and
          archive["filter_setup_ns"] == trace["filter_setup_ns"] and
          (archive["filter_setup_ns"] > 0) == (job["route"] == "loss-three") and
          trace["persistent_filter_bytes"] == (264 if job["route"] == "loss-three" else 0) and
          archive["training_seconds"] == receipt["training_seconds"] + trace["filter_setup_ns"] / 1e9 and
          archive["training_seconds"] + archive["archive_capture_excluded_seconds"] <= process["wall_seconds"] and
          endpoint.read_bytes() == (out / "model.splat").read_bytes() and
          require_inherited_lease() == fd, "Literal archive receipt, route or synchronized clock differs")
    first_comparison = []
    if job["block"]:
        first_dir, first = first_archive(directory, matrix[0], initial)
        first_comparison = compare_archives(first_dir, first, archive_dir, archive, identity)
    compared = {key: receipt[key] for key in sustained.ENDPOINT if key != "last_loss_sha256"}
    compared["last_loss_sha256"] = sha256(pack("<f", receipt["last_loss"])).hexdigest()
    return dict(**process, **compared, block=job["block"], pair=job["pair"], position=job["position"], route=job["route"],
                archive_directory=archive_dir.name, archive_sha256=digest(archive_dir / "archive.json"),
                rows=archive["rows"], training_seconds=archive["training_seconds"], filter_setup_ns=archive["filter_setup_ns"],
                archive_capture_excluded_seconds=archive["archive_capture_excluded_seconds"],
                exact_retained_phase376=sustained.state_pass(control_state) and all(compared[key] == control[key]
                                                                                  for key in sustained.ENDPOINT),
                comparisons_to_first=first_comparison, telemetry=trace, telemetry_sha256=digest(trace_path),
                receipt_sha256=digest(out / "receipt.json"), development_reads=0, final_reads=0)


def summarize(results):
    check(len(results) == 6 and [row["block"] for row in results] == list(range(6)) and
          len({row[k] for row in results for k in ("cli_pid", "worker_pid")}) == 12 and
          all(row["lease_inherited"] and row["returncode"] == 0 for row in results), "The frozen six-worker matrix is incomplete")
    first = results[0]
    for pair, order in enumerate(ORDERS, start=1):
        arms = [row for row in results if row["pair"] == pair]
        check(tuple(row["route"] for row in arms) == order and [row["position"] for row in arms] == [0, 1],
              "The AB/BA/AB route order differs")
    exact = all(row["exact_retained_phase376"] for row in results) and all(
        len(row["comparisons_to_first"]) == len(STEPS) and all(value["exact"] for value in row["comparisons_to_first"]) and
        all(row[k] == first[k] for k in sustained.ENDPOINT) and
        all(row["telemetry"][kind] == first["telemetry"][kind] for kind in ("view_indices", "pullback_steps", "active_steps"))
        for row in results[1:])
    return dict(scene="kitchen", exact_gate=exact, workers=results, captured_steps=list(STEPS),
                fresh_pairs=len(ORDERS), route_order=[list(order) for order in ORDERS],
                performance_scope="Synchronized training archive clock. Development scoring is separate.",
                development_reads=0, final_reads=0)
