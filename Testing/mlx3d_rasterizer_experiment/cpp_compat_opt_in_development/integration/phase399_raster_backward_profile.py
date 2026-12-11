"""Split the existing deterministic raster backward diagnostic on Kitchen."""

from time import perf_counter_ns
from unittest.mock import patch

import phase384_v4_profile as profile
import phase388_cold_restart as recovery
import phase398_compact_loss_profile as compact_profile
import run_phase398_compact_loss_profile as compact_runner
from qualification_common import HERE, digest
from run_phase297_replay import check
from run_phase334_kitchen_final import GPU_CEILING

STAGE = "399"
WORKLOAD = "deterministic-backward-profile"
P398_SHA = "9507851baa4b003ead7a65cfc522c37ec98e0a6cc173952e4e311c601d5fd2f6"
SUBSTAGES = ("backward_factors", "backward_tiles", "backward_key_sort", "backward_row_reduce")
FALLBACK = "backward_clamped_vjp"
SOURCES = tuple(dict.fromkeys((
    "phase399_raster_backward_profile.py", *compact_runner.SOURCES, "run_phase398_compact_loss_profile.py",
    "../../../../mlx_gs/training/deterministic_shape.py",
)))


def binding():
    from mlx_gs.training import practical_checkpoint as codec
    from mlx_gs.training.directional_identity import checkpoint_identity

    _, original = compact_profile.binding("kitchen")
    report, directory = recovery.archived_supervisor("PHASE399_P398_KITCHEN_REPORT", P398_SHA, "398", 1)
    native = report["matrix"]
    manifest = report["manifest"]
    worker, = recovery.authenticated_workers(report, directory, lambda job: job == original)
    check(manifest["jobs"] == [original] and native == worker["result"]["result"] and native["exact_gate"] and
          native["scene"] == "kitchen" and native["next_focus"] == "raster_backward" and
          native["compact_loss_sha256"] == recovery.CANDIDATE_SHA and
          all(digest(HERE / name) == manifest["scripts"][name] for name in
              (*compact_runner.SOURCES, "run_phase398_compact_loss_profile.py")),
          "Archived compact Kitchen attribution does not match the frozen route")
    retained = directory / "profile-kitchen.private"
    identity = checkpoint_identity(original["descriptor_sha256"])
    for row in native["cases"]:
        case = row["case"]
        paths = {"baseline": retained / f"{case}-full.splat", "fork": retained / f"{case}-instrumented.splat"}
        check(row["exact_phase383"] and row["detached_loss_cotangent_exact"] and
              profile.prior_cost.compare_checkpoints(codec, paths, identity, row["output_signatures"]) ==
              row["checkpoint_sha256"] == original["checkpoint_sha256"][case],
              "Archived compact Kitchen checkpoint or detached cotangent differs")
    job = dict(original, stage=STAGE, workload=WORKLOAD, phase398_report_sha256=P398_SHA,
               phase398_worker_sha256=worker["checkpoint"]["report_sha"])
    return original, job, native


def split_diagnostics(outer_instrument, mx, session, target, camera):
    from mlx_gs.training import deterministic_shape, deterministic_shape_keyfix as keyfix

    spans = {}
    backward = keyfix._backward

    def record(name, action, inputs):
        mx.eval(inputs)
        start = perf_counter_ns()
        value = action()
        mx.eval(value)
        check(name not in spans, "Duplicate deterministic backward span")
        spans[name] = [perf_counter_ns() - start]
        return value

    def observed_backward(*call_args, **call_kwargs):
        kernels = deterministic_shape.backward_kernels
        argsort = mx.argsort
        vjp = mx.vjp

        def named_kernel(kernel, name):
            def invoke(**kwargs):
                return record(name, lambda: kernel(**kwargs), kwargs["inputs"])

            return invoke

        def observed_kernels():
            return tuple(named_kernel(kernel, name) for kernel, name in
                         zip(kernels(), ("backward_factors", "backward_tiles", "backward_row_reduce"), strict=True))

        def observed_argsort(keys, *args, **kwargs):
            return record("backward_key_sort", lambda: argsort(keys, *args, **kwargs), keys)

        def observed_vjp(function, primals, cotangents):
            if (getattr(function, "__module__", None), getattr(function, "__name__", None)) != (
                    deterministic_shape.__name__, "selected_conics"):
                return vjp(function, primals, cotangents)
            return record(FALLBACK, lambda: vjp(function, primals, cotangents), (primals, cotangents))

        with (patch.object(deterministic_shape, "backward_kernels", observed_kernels),
              patch.object(mx, "argsort", observed_argsort),
              patch.object(mx, "vjp", observed_vjp)):
            return backward(*call_args, **call_kwargs)

    with patch.object(keyfix, "_backward", observed_backward):
        outputs, outer, exact = outer_instrument(mx, session, target, camera)
    check(all(name in spans and len(spans[name]) == 1 and spans[name][0] > 0 for name in SUBSTAGES) and
          not (set(outer) & set(spans)), "Missing or overlapping deterministic backward span labels")
    return outputs, dict(outer, **spans), exact


def routing(case):
    stages = case["diagnostic_stages"]
    names = (*SUBSTAGES, FALLBACK) if FALLBACK in stages else SUBSTAGES
    ranked = sorted(names, key=lambda name: (-stages[name]["median_ms"], name))
    top, alternate = ranked[:2]
    elapsed = stages[top]["median_ms"]
    eligible = (elapsed >= 1.10 * stages[alternate]["median_ms"] and
                elapsed >= 0.10 * case["full_step"]["median_ms"] and
                stages[top]["p90_ms"] <= 1.30 * elapsed)
    return dict(case=case["case"], camera=case["camera"], leading_substage=top, next_substage=alternate,
                clamped_fallback_observed=FALLBACK in names, routing_eligible=eligible,
                leader_to_runner_up=elapsed/stages[alternate]["median_ms"])


def execute(mx, job, directory):
    original, expected, anchor = binding()
    check(job == expected, "Unexpected Kitchen deterministic backward profile")
    outer = profile.instrument
    with patch.object(profile, "instrument", lambda *args: split_diagnostics(outer, *args)):
        result = compact_profile.execute(mx, original, directory)
    cases = result["cases"]
    check(result["exact_gate"] and all(
        row["case"] == old["case"] and row["detached_loss_cotangent_exact"] and
        row["checkpoint_sha256"] == old["checkpoint_sha256"] and row["output_signatures"] == old["output_signatures"]
        for row, old in zip(cases, anchor["cases"], strict=True)
    ), "Uninstrumented or instrumented checkpoint differs from authentic Phase 398")
    rankings = [routing(row) for row in cases]
    proposed = rankings[0]["leading_substage"]
    focus = (proposed if all(row["routing_eligible"] and row["leading_substage"] == proposed
                             for row in rankings) else "mixed-or-inconclusive")
    return dict(result, phase398_report_sha256=P398_SHA, phase398_worker_sha256=job["phase398_worker_sha256"],
                baseline_rankings=result["rankings"], rankings=rankings, next_focus=focus,
                routing_scope="Non-additive independently fenced raster backward substages in Kitchen only.",
                diagnostic_scope=result["diagnostic_scope"] + " Backward substages and their enclosing span overlap. "
                "The key sort fence excludes key construction; the clamped VJP fence excludes its cotangent "
                "preparation and charges its re-evaluated forward when materialized.")
