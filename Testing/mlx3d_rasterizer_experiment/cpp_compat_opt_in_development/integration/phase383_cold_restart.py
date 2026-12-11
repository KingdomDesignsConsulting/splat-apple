"""Qualify projection reuse across a fresh Room process and population edit."""

from hashlib import sha256
from pathlib import Path
from struct import pack
from unittest.mock import patch

import run_phase181_matched_capacity as admission
from phase140_gpu_lease import require_inherited_lease
from qualification_common import HERE, ROOT, digest, write_report
from run_phase140_143 import label
from run_phase297_replay import check
from run_phase337_prepared_process_restart import child, prior, read
from run_phase380_directional_room_restart import (
    CAMERA, FIXTURE, GPU_CEILING, LIMIT, PINS, STORE, V4, base_args,
    checkpoint_identity, codec, inputs, read_training,
)
from run_phase382_fork_optimizer import FORK, FORK_SHA

STAGE = "383"
SPLIT = 237
COVERAGE = (
    ("v4-full", "v4", 0, LIMIT),
    ("fork-full", "fork", 0, LIMIT),
    ("fork-prefix", "fork", 0, SPLIT),
    ("fork-resume", "fork", SPLIT, LIMIT),
)
MODULE = (
    "Testing.mlx3d_rasterizer_experiment.cpp_compat_opt_in_development.integration."
    "phase291_320.phase383_observe_restart"
)
P380_READBACK = "phase291_320/phase380_directional_room_restart_readback.json"
P380_SHA = "945ccbbc1d1b458c4cba1071b587468fee36e5f98e630e2b40bca712282eb10d"
ACTIVATION = dict(step=238, view=134, rows=3, interactions=3, tile_visits=7518)
SOURCES = (
    "phase383_cold_restart.py",
    "phase291_320/phase383_observe_restart.py",
    "run_phase380_directional_room_restart.py",
    "run_phase382_fork_optimizer.py",
    "run_phase337_prepared_process_restart.py",
    "phase291_320/wheels.json",
    P380_READBACK,
    FIXTURE,
    FORK,
    "../../../../mlx_gs/training/practical_checkpoint.py",
    "../../../../mlx_gs/training/practical_session.py",
    *(f"../../../../{path}" for path in PINS),
)


def jobs():
    _, _, spec = inputs()
    check(GPU_CEILING == 15 and digest(HERE/FORK) == FORK_SHA and
          digest(HERE/P380_READBACK) == P380_SHA and
          all(digest(ROOT/path) == sha for path, sha in PINS.items()),
          "Projection restart inputs or comparison sources differ")
    return [dict(stage=STAGE, kind="real", workload="projection-restart",
                 density="4096x384x256", block=block, mode=mode, route=route,
                 start=start, end=end, seed=spec["seed"], gpu_ceiling=GPU_CEILING,
                 descriptor_sha256=V4, prepared_sha256=STORE)
            for block, (mode, route, start, end) in enumerate(COVERAGE)]


def compare_state(baseline_path, current_path, header, arrays):
    baseline_header, baseline_arrays = codec.load(baseline_path, checkpoint_identity(V4))
    check(arrays.keys() == baseline_arrays.keys() and len(arrays) == 19,
          "Checkpoint comparison requires all 19 named tensors")
    exact = {
        name: value.shape == baseline_arrays[name].shape and
        value.dtype == baseline_arrays[name].dtype and
        value.tobytes() == baseline_arrays[name].tobytes()
        for name, value in arrays.items()
    }
    return dict(checkpoint=baseline_path.read_bytes() == current_path.read_bytes(),
                header=baseline_header == header, tensors=exact)


def previous(directory, job):
    name = label(job)
    manifest = read(directory/"manifest.json")
    with patch.object(admission, "CEILING", GPU_CEILING):
        current = admission.verify(directory, name, job, manifest)
        check(current is not None, "Prior Room worker receipt is missing")
        marker, _ = current
        original = Path(marker["original"]).resolve(strict=True)
        check(admission.verify(original, name, job, manifest) == current,
              "Prior Room worker differs from its original guarded receipt")
    out, result = prior(original, job)
    trace = original/f"{name}.telemetry.json"
    check(digest(trace) == result["telemetry_sha256"] and read(trace) == result["telemetry"],
          "Prior Room telemetry differs")
    return out, result


def execute(directory, job, fd):
    matrix = jobs()
    check(job in matrix and require_inherited_lease() == fd, "Invalid projection restart worker")
    descriptor, storage, spec = inputs()
    name = label(job)
    out = directory/f"{name}.private"
    telemetry_path = directory/f"{name}.telemetry.json"
    start, end = job["start"], job["end"]
    argv = [*base_args(descriptor, storage), "--out", str(out), "--steps", str(end-start),
            "--preview-camera", CAMERA]
    resume_sha = None
    if start:
        prefix, parent = previous(directory, matrix[2])
        resume_sha = parent["checkpoint_sha256"]
        argv += ["--resume", str(prefix/"model.splat"), "--resume-sha256", resume_sha]
    process = child(directory, name, fd, MODULE, [
        job["route"], str(start), str(end), str(telemetry_path), "--", *argv,
    ])
    receipt, header, arrays = read_training(
        out, spec, checkpoint_identity(V4), start, end, resume_sha, process["wall_seconds"],
    )
    telemetry = read(telemetry_path)
    samples = [(start, "before"), *((step, "periodic") for step in range(start+1, end+1) if step % 60 == 0),
               (end, "after")]
    check(receipt == read(directory/f"{name}.stdout.json") and
          telemetry["pid"] == process["cli_pid"] and telemetry["route"] == job["route"] and
          telemetry["start"] == start and telemetry["end"] == end and
          telemetry["view_indices"] == receipt["view_indices"] and
          [row["step"] for row in telemetry["step_outputs"]] == list(range(max(start, SPLIT)+1, end+1)) and
          [(row["step"], row["point"]) for row in telemetry["resources"]] == samples and
          all(row["free_pct"] >= 20 and row["allocator"]["active"]+row["allocator"]["cache"] <= 13*2**30
              for row in telemetry["resources"]) and
          require_inherited_lease() == fd, "Projection restart receipt, subprocess or telemetry differs")
    comparisons = {}
    if job["route"] == "fork" and end == LIMIT:
        baseline, baseline_result = previous(directory, matrix[0])
        comparisons["v4"] = compare_state(baseline/"model.splat", out/"model.splat", header, arrays)
    if start:
        uninterrupted, uninterrupted_result = previous(directory, matrix[1])
        comparisons["fork_full"] = compare_state(
            uninterrupted/"model.splat", out/"model.splat", header, arrays,
        )
    keys = ("checkpoint_sha256", "preview_descriptor_sha256", "preview_frame_sha256",
            "preview_interactions", "events", "view_indices", "population", "edits", "training_seconds")
    result = dict(**process, **{key: receipt[key] for key in keys},
                  mode=job["mode"], start=start, end=end, resume_sha256=resume_sha,
                  last_loss_sha256=sha256(pack("<f", receipt["last_loss"])).hexdigest(),
                  receipt_sha256=digest(out/"receipt.json"), telemetry_sha256=digest(telemetry_path),
                  telemetry=telemetry, comparison=comparisons)
    if start:
        verdict = summarize([baseline_result, uninterrupted_result, parent, result])
        verdict_path = directory/f"{name}.verdict.json"
        write_report(verdict_path, verdict)
        result["verdict_sha256"] = digest(verdict_path)
        check(verdict["exact_restart_gate"], "Projection reuse failed the exact cold restart gate")
    return result


def summarize(results):
    baseline, uninterrupted, prefix, resumed = results
    endpoint = read(HERE/P380_READBACK)
    worker_pids = {row["worker_pid"] for row in results}
    cli_pids = {row["cli_pid"] for row in results}
    check(len(worker_pids) == len(cli_pids) == 4 and not worker_pids & cli_pids and
          all(row["lease_inherited"] and row["returncode"] == 0 for row in results) and
          [row["mode"] for row in results] == [mode for mode, *_ in COVERAGE] and
          resumed["resume_sha256"] == prefix["checkpoint_sha256"],
          "Room restart did not execute four distinct admitted processes with the bound prefix")
    peers = (baseline, uninterrupted, resumed)
    endpoint_keys = ("checkpoint_sha256", "preview_descriptor_sha256", "preview_frame_sha256",
                     "preview_interactions", "last_loss_sha256", "population", "edits")
    outputs_exact = all(all(row[key] == baseline[key] for key in endpoint_keys) for row in peers)
    baseline_matches_retained = all((
        baseline["checkpoint_sha256"] == endpoint["checkpoint_sha256"],
        baseline["preview_frame_sha256"] == endpoint["internal_frame_sha256"],
        baseline["preview_interactions"] == endpoint["preview_interactions"],
        baseline["events"] == endpoint["events"],
    ))
    coverage_exact = all((
        baseline["view_indices"] == uninterrupted["view_indices"] ==
        prefix["view_indices"] + resumed["view_indices"],
        baseline["events"] == uninterrupted["events"] == prefix["events"] + resumed["events"],
    ))
    traces = [row["telemetry"] for row in peers]
    measured = [trace["step_outputs"] for trace in traces]
    step_outputs_exact = measured[0] == measured[1] == measured[2]
    branch_coverage = all((
        traces[0]["active_steps"] == traces[1]["active_steps"] ==
        prefix["telemetry"]["active_steps"] + traces[2]["active_steps"],
        len(traces[0]["active_steps"]) == endpoint["telemetry"]["active_updates"],
        traces[2]["active_steps"] == [ACTIVATION],
        traces[2]["pullback_steps"] == [ACTIVATION["step"]],
        traces[0]["pullback_steps"] == traces[1]["pullback_steps"] ==
        prefix["telemetry"]["pullback_steps"] + traces[2]["pullback_steps"],
    ))
    comparisons = (uninterrupted["comparison"]["v4"], resumed["comparison"]["v4"],
                   resumed["comparison"]["fork_full"])
    state_exact = all(row["checkpoint"] and row["header"] and all(row["tensors"].values())
                      for row in comparisons)
    return dict(exact_restart_gate=all((outputs_exact, baseline_matches_retained, coverage_exact,
                                       step_outputs_exact, branch_coverage, state_exact)),
                endpoint=LIMIT, split_step=SPLIT, tensor_count=19, workers=results,
                exact_endpoints=outputs_exact, retained_baseline_exact=baseline_matches_retained,
                exact_exposures_and_events=coverage_exact, exact_step_outputs=step_outputs_exact,
                exact_checkpoint_state=state_exact, directional_coverage=branch_coverage,
                resumed_active_steps=traces[2]["active_steps"], source_image_reads=0, dev_reads=0, final_reads=0)
