"""Qualify the frozen three-lane loss across a Room cold restart and two edits."""
from hashlib import sha256
import os
from pathlib import Path
from statistics import median
from struct import pack
from unittest.mock import patch

import phase383_cold_restart as projection
import phase387_loss_work as screening
import run_phase181_matched_capacity as admission
from phase140_gpu_lease import require_inherited_lease
from qualification_common import HERE, ROOT, digest, write_report
from run_phase140_143 import label
from run_phase297_replay import check
from run_phase337_prepared_process_restart import child, read
from run_phase380_directional_room_restart import (
    CAMERA, GPU_CEILING, LIMIT, PINS, STORE, V4, base_args, checkpoint_identity, codec, inputs, read_training,
)

STAGE = "388"
WORKLOAD = "loss-restart"
SPLIT = 117
ROUTE = "loss-three"
COVERAGE = (("candidate-full", 0, LIMIT), ("candidate-prefix", 0, SPLIT), ("candidate-resume", SPLIT, LIMIT))
WINDOW = (118, 119, 120, 121, 237, 238, 239, 240, 241)
BASELINE_WINDOW = (238, 239, 240, 241)
EARLY_ACTIVATION = dict(step=121, view=202, rows=8, interactions=8, tile_visits=16040)
P387_SHA = "44ba9d73a8585bb1639c9b41cca54d99025a41353935eaac114addbc525b3359"
CANDIDATE_SHA = "f5c14dbbb4441d61a94a45f299f93ecb476411643926444dd37fe60bd6af3531"
MODULE = (
    "Testing.mlx3d_rasterizer_experiment.cpp_compat_opt_in_development.integration."
    "phase291_320.phase388_observe_loss_restart"
)
SOURCES = tuple(dict.fromkeys(("phase388_cold_restart.py", "phase291_320/phase388_observe_loss_restart.py",
                              *projection.SOURCES, *screening.SOURCES, "run_phase383_projection_qualification.py")))
ENDPOINT_FIELDS = ("checkpoint_sha256", "preview_descriptor_sha256", "preview_frame_sha256", "preview_interactions",
                   "last_loss_sha256", "population", "edits")


def archived_supervisor(env, sha, phase, expected_workers):
    path = Path(os.environ[env]).resolve(strict=True)
    check(digest(path) == sha, f"Frozen Phase {phase} supervisor report differs")
    supervisor = read(path)
    directory = path.with_name(path.stem + "_artifacts")
    manifest = supervisor["manifest"]
    check(supervisor["phase"] == phase and supervisor["status"] == "PASS" and
          supervisor["executed_verified"] == len(supervisor["workers"]) == expected_workers and
          supervisor["reused"] == 0 and supervisor["peak_admitted_pct"] <= GPU_CEILING == 15 and
          read(directory / "manifest.json") == manifest, f"Frozen Phase {phase} admission or source manifest differs")
    return supervisor, directory


def authenticated_workers(supervisor, directory, wanted):
    manifest = supervisor["manifest"]
    matches = []
    with patch.object(admission, "CEILING", GPU_CEILING):
        for row in supervisor["workers"]:
            job = row["result"]["job"]
            if wanted(job):
                check(label(job) == row["name"] and admission.verify(directory, row["name"], job, manifest) ==
                      (row["checkpoint"], row["result"]), "Archived GPU worker receipt differs")
                matches.append(row)
    return matches


def accepted_candidate():
    supervisor, directory = archived_supervisor("PHASE388_P387_REPORT", P387_SHA, "387", 2)
    manifest = supervisor["manifest"]["scripts"]
    check(manifest[screening.CANDIDATE] == digest(HERE / screening.CANDIDATE) == CANDIDATE_SHA and
          all(digest(HERE / source) == manifest[source] for source in screening.SOURCES) and
          all(supervisor["matrix"][key] for key in ("exact_gate", "intermediate_adjoint_gate", "cost_gate")),
          "Frozen candidate source or Phase 387 qualification differs")
    workers = authenticated_workers(supervisor, directory, lambda job: job["workload"] == screening.WORKLOAD)
    check([row["result"]["job"]["scene"] for row in workers] == list(screening.previous.cost.SCENES),
          "Phase 387 scene matrix differs")
    for worker in workers:
        job, native = worker["result"]["job"], worker["result"]["result"]
        scene = job["scene"]
        check(native == supervisor["matrix"]["scenes"][scene] and native["exact_gate"] and native["cost_gate"] and
              native["intermediate_adjoint_equality"] and [row["case"] for row in native["cases"]] == ["active", "ordinary"],
              "Phase 387 source-specific scene gate differs")
        for case in native["cases"]:
            name = case["case"]
            state = directory / f"loss-{scene}.private"
            identity = checkpoint_identity(job["descriptor_sha256"])
            paths = {"baseline": state / f"{name}-baseline.splat", "fork": state / f"{name}-candidate.splat"}
            timing = case["timing"]
            samples = timing["measured_pairs"]
            ratios = [row["observations"]["candidate"]["elapsed_ns"] / row["observations"]["baseline"]["elapsed_ns"]
                      for row in samples]
            check(case["exact_gate"] and case["cost_gate"] and case["diagnostic"]["intermediate_adjoint"]["exact"] and
                  len(samples) == 12 and len(timing["warm_pairs"]) == 2 and ratios == timing["paired_ratios"] and
                  median(ratios) == timing["median_paired_ratio"] <= 0.98 and
                  screening.previous.cost.compare_checkpoints(codec, paths, identity,
                      case["candidate"]["output_signatures"]) == job["checkpoint_sha256"][name] ==
                      case["baseline_checkpoint_sha256"] == case["candidate"]["checkpoint_sha256"],
                  "Phase 387 retained timing or checkpoint differs")


def retained_v4(spec):
    supervisor, directory = archived_supervisor(
        "PHASE384_P383_REPORT", screening.previous.profile.REPORT_SHA, "383", 6,
    )
    check(all(digest(HERE / source) == supervisor["manifest"]["scripts"][source] for source in projection.SOURCES),
          "Retained v4 source differs from its Phase 383 manifest")
    row, = authenticated_workers(supervisor, directory, lambda job: job["workload"] == "projection-restart" and
                                 job["mode"] == "v4-full" and job["route"] == "v4")
    job = row["result"]["job"]
    out, result = projection.previous(directory, job)
    check(result == row["result"]["result"] and job in projection.jobs(), "Wrong retained v4 control worker")
    receipt, _, arrays = read_training(out, spec, checkpoint_identity(V4), 0, LIMIT, None, result["wall_seconds"])
    telemetry = result["telemetry"]
    retained = read(HERE / projection.P380_READBACK)
    check(digest(out / "receipt.json") == result["receipt_sha256"] and
          receipt == read(directory / f"{row['name']}.stdout.json") and result["checkpoint_sha256"] ==
          receipt["checkpoint_sha256"] == retained["checkpoint_sha256"] and
          result["preview_frame_sha256"] == receipt["preview_frame_sha256"] == retained["internal_frame_sha256"] and
          result["events"] == receipt["events"] == retained["events"] and len(arrays) == 19 and
          telemetry["view_indices"] == receipt["view_indices"] == spec["sampler_order"][:LIMIT] and
          len(telemetry["active_steps"]) == retained["telemetry"]["active_updates"] == 52 and
          [row["step"] for row in telemetry["step_outputs"]] == list(BASELINE_WINDOW),
          "Retained v4 control, telemetry or Phase 380 endpoint differs")
    return out, result, row["checkpoint"]["report_sha"]


def jobs():
    _, _, spec = inputs()
    check(GPU_CEILING == 15 and digest(HERE / projection.P380_READBACK) == projection.P380_SHA and
          all(digest(ROOT / name) == sha for name, sha in PINS.items()), "Frozen Room restart runtime differs")
    accepted_candidate()
    _, baseline, baseline_sha = retained_v4(spec)
    return [dict(stage=STAGE, kind="real", workload=WORKLOAD, mode=mode, route=ROUTE, scene="room", block=block,
                 density="4096x384x256", seed=spec["seed"], start=start, end=end, gpu_ceiling=GPU_CEILING,
                 descriptor_sha256=V4, prepared_sha256=STORE, candidate_sha256=CANDIDATE_SHA,
                 phase387_report_sha256=P387_SHA, v4_worker_sha256=baseline_sha,
                 v4_checkpoint_sha256=baseline["checkpoint_sha256"], v4_telemetry_sha256=baseline["telemetry_sha256"])
            for block, (mode, start, end) in enumerate(COVERAGE)]


def execute(directory, job, fd):
    matrix = jobs()
    check(job in matrix and require_inherited_lease() == fd, "Invalid three-lane Room worker")
    directory = Path(directory)
    descriptor, storage, spec = inputs()
    baseline_path, baseline, _ = retained_v4(spec)
    name = label(job)
    out = directory / f"{name}.private"
    telemetry_path = directory / f"{name}.telemetry.json"
    start, end = job["start"], job["end"]
    argv = [*base_args(descriptor, storage), "--out", str(out), "--steps", str(end - start), "--preview-camera", CAMERA]
    resume_sha = None
    if start:
        prefix, parent = projection.previous(directory, matrix[1])
        resume_sha = parent["checkpoint_sha256"]
        argv.extend(("--resume", str(prefix / "model.splat"), "--resume-sha256", resume_sha))
    process = child(directory, name, fd, MODULE, [ROUTE, str(start), str(end), str(telemetry_path), "--", *argv])
    receipt, header, arrays = read_training(out, spec, checkpoint_identity(V4), start, end, resume_sha,
                                            process["wall_seconds"])
    telemetry = read(telemetry_path)
    resource_points = [(start, "before"), *((i, "periodic") for i in range(start + 1, end + 1) if i % 60 == 0),
                       (end, "after")]
    check(receipt == read(directory / f"{name}.stdout.json") and telemetry["pid"] == process["cli_pid"] and
          telemetry["route"] == ROUTE and (telemetry["start"], telemetry["end"]) == (start, end) and
          telemetry["view_indices"] == receipt["view_indices"] and
          [row["step"] for row in telemetry["step_outputs"]] == [step for step in WINDOW if start < step <= end] and
          all(row["view"] == spec["sampler_order"][row["step"] - 1] and
              set(row["outputs"]) == {"loss", "rgb", *codec.FIELDS} and
              all(value["dtype"] == "<f4" and len(value["sha256"]) == 64 for value in row["outputs"].values())
              for row in telemetry["step_outputs"]) and
          telemetry["cache_limit_bytes"] == telemetry["ending_cache_limit_bytes"] == 6 * 2**30 and
          telemetry["persistent_filter_bytes"] == 264 and
          [(row["step"], row["point"]) for row in telemetry["resources"]] == resource_points and
          all(row["free_pct"] >= 20 and row["allocator"]["active"] + row["allocator"]["cache"] <= 13 * 2**30
              for row in telemetry["resources"]) and require_inherited_lease() == fd,
          "Three-lane Room receipt, resource history or telemetry differs")
    compare = {}
    if end == LIMIT:
        compare["v4"] = projection.compare_state(baseline_path / "model.splat", out / "model.splat", header, arrays)
        compare["v4"]["preview_descriptor"] = (baseline_path / "preview.json").read_bytes() == (out / "preview.json").read_bytes()
    if start:
        full_path, uninterrupted = projection.previous(directory, matrix[0])
        compare["candidate_full"] = projection.compare_state(full_path / "model.splat", out / "model.splat", header, arrays)
        compare["candidate_full"]["preview_descriptor"] = (full_path / "preview.json").read_bytes() == (out / "preview.json").read_bytes()
    retain = ("checkpoint_sha256", "preview_descriptor_sha256", "preview_frame_sha256", "preview_interactions",
              "events", "view_indices", "population", "edits", "training_seconds")
    result = dict(**process, **{key: receipt[key] for key in retain}, start=start, end=end, mode=job["mode"],
                  resume_sha256=resume_sha, last_loss_sha256=sha256(pack("<f", receipt["last_loss"])).hexdigest(),
                  receipt_sha256=digest(out / "receipt.json"), telemetry_sha256=digest(telemetry_path),
                  telemetry=telemetry, comparison=compare, retained_v4=baseline_binding(baseline, job))
    if start:
        verdict_path = directory / f"{name}.verdict.json"
        verdict = summarize([uninterrupted, parent, result])
        write_report(verdict_path, verdict)
        result["verdict_sha256"] = digest(verdict_path)
    return result


def baseline_binding(baseline, job):
    return dict(**{key: baseline[key] for key in (*ENDPOINT_FIELDS, "events", "view_indices", "telemetry_sha256")},
                worker_sha256=job["v4_worker_sha256"],
                **{field: baseline["telemetry"][field] for field in ("active_steps", "pullback_steps", "step_outputs")})


def summarize(results):
    full, prefix, resumed = results
    baseline = full["retained_v4"]
    workers = {row["worker_pid"] for row in results}
    children = {row["cli_pid"] for row in results}
    check(len(workers) == len(children) == 3 and not workers & children and
          [(row["mode"], row["start"], row["end"]) for row in results] == list(COVERAGE) and
          all(row["lease_inherited"] and row["returncode"] == 0 and row["retained_v4"] == baseline for row in results) and
          resumed["resume_sha256"] == prefix["checkpoint_sha256"], "Cold restart invocation or retained v4 identity differs")
    outputs_exact = all(all(result[key] == baseline[key] for key in ENDPOINT_FIELDS) for result in (full, resumed))
    state_comparisons = (full["comparison"]["v4"], resumed["comparison"]["v4"], resumed["comparison"]["candidate_full"])
    state_exact = all(row["checkpoint"] and row["header"] and row["preview_descriptor"] and len(row["tensors"]) == 19
                      and all(row["tensors"].values()) for row in state_comparisons)
    exposure_exact = all(baseline[key] == full[key] == prefix[key] + resumed[key] for key in ("view_indices", "events"))
    branch_exact = all(baseline[key] == full["telemetry"][key] == prefix["telemetry"][key] + resumed["telemetry"][key]
                       for key in ("active_steps", "pullback_steps"))
    branch_exact &= len(baseline["active_steps"]) == 52 and all(
        activation in resumed["telemetry"]["active_steps"] for activation in (EARLY_ACTIVATION, projection.ACTIVATION)
    )
    samples = [row["telemetry"]["step_outputs"] for row in results]
    cold_samples_exact = samples[0] == samples[1] + samples[2]
    baseline_samples_exact = [row for row in samples[0] if row["step"] in BASELINE_WINDOW] == baseline["step_outputs"]
    return dict(exact_restart_gate=all((outputs_exact, state_exact, exposure_exact, branch_exact, cold_samples_exact,
                                        baseline_samples_exact)), workers=results, endpoint=LIMIT, split_step=SPLIT,
                tensor_count=19, exact_endpoints=outputs_exact, exact_checkpoint_state=state_exact,
                exact_exposures_and_events=exposure_exact, directional_coverage=branch_exact,
                exact_candidate_step_outputs=cold_samples_exact, exact_retained_v4_step_outputs=baseline_samples_exact,
                candidate_sample_steps=list(WINDOW), retained_v4_sample_steps=list(BASELINE_WINDOW),
                resumed_active_steps=resumed["telemetry"]["active_steps"], source_image_reads=0, dev_reads=0,
                final_reads=0, performance_scope="Recovery only")
