"""Measure the direct RGB loss pullback against the qualified compact loss."""

from time import perf_counter_ns
from unittest.mock import patch

import phase386_loss_work as frozen
import phase387_loss_work as screening
import phase388_cold_restart as recovery
from qualification_common import HERE, digest
from run_phase297_replay import check
from run_phase334_kitchen_final import GPU_CEILING

STAGE = "395"
WORKLOAD = "direct-rgb-loss-pullback"
CANDIDATE = "phase291_320/phase395_loss_candidate.py"
CANDIDATE_SHA = "8f08b87ea7c1750416879726541c30e38fdb2af7674f8fd4a7e013a4aeb223b8"
CPU_WITNESS = "phase291_320/phase395_loss_cpu_witness.py"
SOURCES = tuple(dict.fromkeys((
    "phase395_loss_pullback.py", CANDIDATE, CPU_WITNESS, *recovery.SOURCES, "run_phase387_loss_work.py",
)))


def bindings():
    """Re-authenticate the original compact-loss passing jobs and their receipts."""
    recovery.accepted_candidate()
    report, directory = recovery.archived_supervisor("PHASE388_P387_REPORT", recovery.P387_SHA, "387", 2)
    controls = recovery.authenticated_workers(report, directory, lambda job: job["workload"] == screening.WORKLOAD)
    input_jobs = {row["scene"]: row for row in frozen.jobs()}
    return {
        row["result"]["job"]["scene"]: (
            input_jobs[row["result"]["job"]["scene"]], row["checkpoint"]["report_sha"], row["result"]["result"]["cases"],
        )
        for row in controls
    }


def matched_jobs(selected):
    check(GPU_CEILING == 15 and digest(HERE / CANDIDATE) == CANDIDATE_SHA and
          set(selected) == set(frozen.cost.SCENES),
          "Direct RGB source, fixture matrix or GPU ceiling differs")
    return [dict(selected[scene][0], stage=STAGE, workload=WORKLOAD,
                 phase387_report_sha256=recovery.P387_SHA, phase387_worker_sha256=selected[scene][1],
                 control_source_sha256=recovery.CANDIDATE_SHA, candidate_source_sha256=CANDIDATE_SHA)
            for scene in frozen.cost.SCENES]


def jobs():
    return matched_jobs(bindings())


def execute(mx, job, directory):
    from mlx_gs.training import deterministic_shape_keyfix as keyfix
    from phase291_320 import phase386_loss_candidate, phase387_loss_candidate, phase395_loss_candidate

    selected = bindings()
    check(job in matched_jobs(selected), "Unexpected direct RGB loss job")
    original, worker_sha, controls = selected[job["scene"]]
    cases = iter(controls)
    begin = perf_counter_ns()
    compact = phase387_loss_candidate.make_loss()
    setup_ns = perf_counter_ns() - begin
    check(compact.persistent_weight_bytes == 264 and setup_ns > 0, "Unexpected compact weight provision")

    def readback(engine, baseline, image, target, golden):
        control = next(cases)
        saved = control["candidate"]["actual_loss_cotangent"]
        isolated = frozen.signature(frozen.loss_vjp(engine, baseline, image, target))
        check(isolated == golden == saved == control["candidate"]["isolated_loss_cotangent"],
              "Fresh compact loss cotangent differs from Phase 387")
        return dict(scope="Authentic Phase 387 control", phase387_worker_sha256=worker_sha,
                    isolated_loss_cotangent=isolated, retained_loss_cotangent=saved)

    # The reused worker resolves its baseline and candidate at execution time.
    # Scope both substitutions to this experiment, preserving the original
    # camera preparation, exactness checks, and stopwatch.
    with (patch.object(frozen, "jobs", return_value=[original]),
          patch.object(frozen, "diagnose", readback),
          patch.object(keyfix, "loss_for", compact),
          patch.object(phase386_loss_candidate, "make_loss", phase395_loss_candidate.make_loss)):
        result = frozen.execute(mx, original, directory)
    check(next(cases, None) is None and all(
        row["case"] == prior["case"] and
        row["baseline_checkpoint_sha256"] == prior["candidate"]["checkpoint_sha256"]
        for row, prior in zip(result["cases"], controls, strict=True)
    ), "Fresh compact checkpoint differs from the retained Phase 387 control")
    return dict(result, phase387_report_sha256=recovery.P387_SHA, phase387_worker_sha256=worker_sha,
                baseline_provisioning=dict(prepared_once=True, elapsed_ns=setup_ns, persistent_tensors=2,
                                           payload_bytes=compact.persistent_weight_bytes,
                                           included_in_warm_step_timings=False))
