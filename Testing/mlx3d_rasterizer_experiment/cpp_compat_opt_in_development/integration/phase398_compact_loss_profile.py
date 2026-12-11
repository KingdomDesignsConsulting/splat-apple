"""Refresh Phase 384 attribution on the qualified compact-loss route."""

from unittest.mock import patch

import phase384_v4_profile as profile
import phase388_cold_restart as recovery
from qualification_common import HERE, digest
from run_phase297_replay import check
from run_phase334_kitchen_final import GPU_CEILING

STAGE = "398"
SCENES = profile.prior_cost.SCENES
WORKLOAD = "compact-loss-profile"
SOURCES = tuple(dict.fromkeys((
    "phase398_compact_loss_profile.py", *profile.SOURCES, *recovery.SOURCES, "run_phase387_loss_work.py",
)))


def binding(scene):
    recovery.accepted_candidate()
    original, = profile.jobs(scene)
    check(original["gpu_ceiling"] == GPU_CEILING == 15 and
          digest(HERE / recovery.screening.CANDIDATE) == recovery.CANDIDATE_SHA,
          "Unexpected Phase 398 GPU policy or compact-loss identity")
    job = dict(original, stage=STAGE, workload=WORKLOAD,
               phase387_report_sha256=recovery.P387_SHA, compact_loss_sha256=recovery.CANDIDATE_SHA)
    return original, job


def rank(case):
    stages = case["diagnostic_stages"]
    fraction = 0.10
    repeatability = 1.30
    loss_name, raster_name = "loss_and_image_vjp", "raster_backward"
    loss, raster = stages[loss_name]["median_ms"], stages[raster_name]["median_ms"]
    largest = max(profile.ROUTING_STAGES, key=lambda name: stages[name]["median_ms"])
    lead = loss_name if loss > raster else raster_name if raster > loss else "tie"
    full = case["full_step"]["median_ms"]
    qualified = (
        lead != "tie" and lead == largest and stages[lead]["median_ms"] >= fraction * full and
        stages[lead]["p90_ms"] <= repeatability * stages[lead]["median_ms"]
        and case["detached_loss_cotangent_exact"]
    )
    return dict(case=case["case"], view=case["camera"], largest_observable_stage=largest,
                loss_and_image_vjp_ms=loss, raster_backward_ms=raster, difference_ms=loss-raster,
                loss_to_raster_ratio=loss/raster, comparison_leader=lead, routing_eligible=qualified)


def execute(mx, job, directory):
    from mlx_gs.training import deterministic_shape_keyfix as keyfix
    from phase291_320.phase387_loss_candidate import make_loss

    original, expected = binding(job["scene"])
    check(job == expected, "Unexpected compact attribution job")
    compact = make_loss()
    check(compact.persistent_weight_bytes == 264, "Unexpected compact filter allocation")
    with patch.object(keyfix, "loss_for", compact):
        result = profile.execute(mx, original, directory)
    check(result["exact_gate"] and len(result["cases"]) == 2 and
          all(row["exact_phase383"] and row["detached_loss_cotangent_exact"] for row in result["cases"]),
          "Profile altered the compact loss cotangent or the retained checkpoint")
    ranks = [rank(row) for row in result["cases"]]
    agreed = ranks[0]["comparison_leader"]
    next_focus = (agreed if all(row["routing_eligible"] and row["comparison_leader"] == agreed
                              for row in ranks) else "mixed-or-inconclusive")
    result.pop("room_confirmation_warranted")
    result.pop("routing_reason")
    return dict(result, compact_loss_sha256=recovery.CANDIDATE_SHA, phase387_report_sha256=recovery.P387_SHA,
                rankings=ranks, next_focus=next_focus,
                routing_scope="Within this scene only. Separately fenced diagnostics are non-additive.")
