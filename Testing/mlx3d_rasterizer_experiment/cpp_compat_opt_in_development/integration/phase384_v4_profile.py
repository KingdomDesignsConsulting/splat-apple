"""Profile the existing v4 training step on authenticated Phase 383 states."""
from contextlib import ExitStack
from hashlib import sha256
import json
import os
from pathlib import Path
from statistics import median, quantiles
from time import perf_counter_ns
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import phase383_projection_cost as prior_cost
from qualification_common import HERE, digest
from run_phase164_dense import memory
from run_phase297_replay import check, resource
from run_phase334_kitchen_final import GPU_CEILING

STAGE = "384"
WORKLOAD = "v4-profile"
REPORT_SHA = "a889d2db6d83c5fc9f45b0c70b6bcf5885855575fddf21c1285cc09ea983498f"
WARM = 2
FULL_SAMPLES = 12
DIAGNOSTIC_SAMPLES = 5
ROUTING_STAGES = ("projection_forward", "tile_plan", "raster_forward", "raster_backward",
                  "loss_and_image_vjp", "adam_apply_fenced")
SOURCES = tuple(dict.fromkeys(("phase384_v4_profile.py", *prior_cost.SOURCES,
                              "run_phase377_directional_mechanism.py",
                              "../../../../mlx_gs/renderer/projected_metal.py")))


def prior_binding(scene):
    from mlx_gs.training import practical_checkpoint as codec
    from mlx_gs.training.directional_identity import checkpoint_identity

    check(scene in prior_cost.SCENES and GPU_CEILING == 15, "Unexpected profile scene or admission ceiling")
    source = Path(os.environ["PHASE384_P383_REPORT"]).resolve(strict=True)
    data = source.read_bytes()
    check(sha256(data).hexdigest() == REPORT_SHA, "Frozen Phase 383 supervisor report differs")
    report = json.loads(data)
    check(report["phase"] == "383" and report["status"] == "PASS" and report["executed_verified"] == 6 and
          report["reused"] == 0 and report["peak_admitted_pct"] <= GPU_CEILING and
          report["matrix"]["projection_reuse"] == "experimental", "Prior native profile prerequisites differ")
    artifacts = source.with_name(source.stem + "_artifacts")
    manifest = report["manifest"]
    check(json.loads((artifacts / "manifest.json").read_bytes()) == manifest and
          all(digest(HERE / name) == manifest["scripts"][name] for name in prior_cost.SOURCES),
          "Phase 383 cost source or archived manifest differs")
    row, = (row for row in report["workers"] if row["result"]["job"].get("scene") == scene and
            row["result"]["job"]["workload"] == prior_cost.WORKLOAD)
    checkpoint = row["checkpoint"]
    base = artifacts / row["name"]
    receipt_file = base.with_suffix(".json")
    check(json.loads(base.with_suffix(".checkpoint.json").read_bytes()) == checkpoint and
          checkpoint["manifest"] == manifest and checkpoint["returncode"] == 0 and
          checkpoint["gate"]["ceiling"] == GPU_CEILING and checkpoint["free_memory_pct"] >= 20 and
          digest(receipt_file) == checkpoint["report_sha"] and
          digest(base.with_suffix(".log")) == checkpoint["log_sha"], "Prior cost worker receipt failed authentication")
    receipt = json.loads(receipt_file.read_bytes())
    proof, previous = receipt["result"], receipt["job"]
    check(receipt == row["result"] and receipt["status"] == "PASS" and proof["exact_gate"] and
          proof == report["matrix"]["timing"]["scenes"][scene], "Prior exact cost result differs")

    descriptor, storage, spec, raw = prior_cost.fixture(scene)
    check(previous["descriptor_sha256"] == raw and previous["prepared_sha256"] == spec["prepared_sha256"] and
          previous["slots"] == spec["sampler_order"][:2] and previous["cameras"] == list(prior_cost.CAMERAS[scene]),
          "Prior prepared profile inputs differ")
    identity = checkpoint_identity(raw)
    checkpoint_paths = {}
    check(tuple(case["case"] for case in proof["cases"]) == prior_cost.CASES, "Prior cost cases differ")
    for case in proof["cases"]:
        name = case["case"]
        paths = {route: artifacts / f"cost-{scene}.private" / f"{name}-{route}.splat"
                 for route in prior_cost.ROUTES}
        check(case["exact_gate"] and case["checkpoint_fields"] == 19 and
              prior_cost.compare_checkpoints(codec, paths, identity, case["output_signatures"])
              == case["checkpoint_sha256"], "Prior immutable profile checkpoint differs")
        checkpoint_paths[name] = paths["baseline"]
    return descriptor, storage, spec, identity, previous, proof, checkpoint_paths, checkpoint["report_sha"]


def jobs(scene):
    _, _, _, _, previous, proof, _, worker_sha = prior_binding(scene)
    return [dict(stage=STAGE, kind="real", workload=WORKLOAD, mode=scene, scene=scene,
                 block=prior_cost.SCENES.index(scene), seed=previous["seed"], density=previous["density"],
                 gpu_ceiling=GPU_CEILING, descriptor_sha256=previous["descriptor_sha256"],
                 prepared_sha256=previous["prepared_sha256"], slots=previous["slots"], cameras=previous["cameras"],
                 phase383_report_sha256=REPORT_SHA, phase383_worker_sha256=worker_sha,
                 checkpoint_sha256={case["case"]: case["checkpoint_sha256"] for case in proof["cases"]})]


def distribution(samples):
    check(len(samples) >= 2 and min(samples) > 0, "Invalid synchronized timing series")
    return dict(samples_ns=samples, median_ms=median(samples) / 1e6,
                p90_ms=quantiles(samples, n=10, method="inclusive")[-1] / 1e6,
                min_ms=min(samples) / 1e6, max_ms=max(samples) / 1e6)


def instrument(mx, session, target, camera):
    from mlx_gs.training import deterministic_shape_keyfix as keyfix, directional_mean

    spans, loss_cotangents = {}, []
    original_project, original_vjp = keyfix.project, mx.vjp
    original_plan, original_kernels = keyfix.tile_plan, keyfix.forward_kernels
    original_backward, original_loss = keyfix._backward, keyfix.loss_for
    original_directional = directional_mean.pullback

    def timed(name, action, inputs=(), state=()):
        mx.eval(inputs)
        start = perf_counter_ns()
        value = action()
        mx.eval(value, state() if callable(state) else state)
        spans.setdefault(name, []).append(perf_counter_ns() - start)
        return value

    def project(params, view):
        return timed("projection_forward", lambda: original_project(params, view), (params, view.W2C))

    def vjp(function, primals, cotangents):
        if (getattr(function, "__module__", None), getattr(function, "__name__", None)) != (
                keyfix.__name__, "original_geometry"):
            return original_vjp(function, primals, cotangents)
        # The inner primal is charged once to this independently fenced recompute plus VJP.
        with patch.object(keyfix, "project", original_project):
            return timed("explicit_second_projection_vjp", lambda: original_vjp(function, primals, cotangents),
                         (primals, cotangents))

    def plan(*args):
        return timed("tile_plan", lambda: original_plan(*args), args[:4])

    def kernels():
        forward, *other = original_kernels()

        def raster(**kwargs):
            return timed("raster_forward", lambda: forward(**kwargs), kwargs["inputs"])

        return raster, *other

    def backward(projected, cotangent, projection_inputs, view, ids, offsets, spec, clamped):
        loss_cotangents.append(cotangent)
        return timed("raster_backward", lambda: original_backward(projected, cotangent, projection_inputs, view,
                     ids, offsets, spec, clamped), (projected, cotangent, projection_inputs, ids, offsets, spec, clamped))

    def pullback(projected, cotangent, view, *args, **kwargs):
        return timed("directional_pullback", lambda: original_directional(projected, cotangent, view, *args, **kwargs),
                     (projected, cotangent, args, kwargs))

    def loss(image, target):
        return timed("loss_forward", lambda: original_loss(image, target), (image, target))

    optimizer_class = type(next(iter(session.optimizers.values())))
    original_apply = optimizer_class.apply_gradients

    def apply(optimizer, grads, params):
        return timed("adam_apply_fenced", lambda: original_apply(optimizer, grads, params),
                     (grads, params, optimizer.state), lambda: optimizer.state)

    with ExitStack() as stack:
        for owner, name, fn in ((keyfix, "project", project), (mx, "vjp", vjp), (keyfix, "tile_plan", plan),
                                (keyfix, "forward_kernels", kernels), (keyfix, "_backward", backward),
                                (directional_mean, "pullback", pullback), (keyfix, "loss_for", loss),
                                (optimizer_class, "apply_gradients", apply)):
            stack.enter_context(patch.object(owner, name, fn))
        outputs = session.step(target, camera)
        prior_cost.materialize(mx, session, outputs)

    check(len(loss_cotangents) == 1 and len(spans["adam_apply_fenced"]) == len(prior_cost.FIELDS),
          "Diagnostic did not observe exactly one raster loss VJP and five Adam calls")
    rgb = mx.stop_gradient(outputs[1])
    isolated_loss, upstream = timed("loss_and_image_vjp", lambda: mx.value_and_grad(
        lambda image: original_loss(image, target))(rgb), (rgb, target))
    check(prior_cost.array_signature(isolated_loss) == prior_cost.array_signature(outputs[0]),
          "Isolated objective does not equal the actual loss")
    cotangent_exact = prior_cost.array_signature(upstream) == prior_cost.array_signature(loss_cotangents[0])
    return outputs, spans, cotangent_exact


def room_routing(cases):
    leaders = [max(ROUTING_STAGES, key=lambda name: row["diagnostic_stages"][name]["median_ms"])
               for row in cases]
    if len(set(leaders)) != 1:
        return False, "The leading observable stage differs between the active and ordinary Kitchen states."
    leader = leaders[0]
    for row in cases:
        stage = row["diagnostic_stages"][leader]
        center = stage["median_ms"]
        if (center < 0.10 * row["full_step"]["median_ms"] or stage["p90_ms"] > 1.30 * center or
                (leader == "loss_and_image_vjp" and not row["detached_loss_cotangent_exact"])):
            return False, "Kitchen stage evidence missed the materiality, repeatability, or exactness rule."
    return True, f"{leader} leads both Kitchen states and passes the materiality, repeatability, and exactness rule."


def execute(mx, job, directory):
    from mlx_gs.prepared_train import POLICY
    from mlx_gs.prepared_train_streamed import open_prepared
    from mlx_gs.training import practical_checkpoint as codec
    from mlx_gs.training.deterministic_shape_directional import DirectionalShapeSession
    from mlx_gs.training.practical_session import PopulationPolicy

    check(job in jobs(job["scene"]), "Unexpected native v4 profile job")
    descriptor, storage, spec, identity, _, proof, prior_paths, _ = prior_binding(job["scene"])
    evidence = Path(directory) / f"profile-{job['scene']}.private"
    evidence.mkdir(mode=0o700)
    prepared_cases = []
    with open_prepared(descriptor, job["descriptor_sha256"], storage) as (checked, arrays):
        check(checked == spec and {key: prior_cost.array_signature(arrays[key]) for key in prior_cost.FIELDS}
              == proof["initial_parameter_signatures"], "Prepared parameters differ from Phase 383")
        params = {key: mx.array(arrays[key]) for key in prior_cost.FIELDS}
        for case, slot in zip(prior_cost.CASES, job["slots"], strict=True):
            pixels = arrays["targets"][slot]
            check(prior_cost.array_signature(pixels)["sha256"] == proof["target_sha256"][case],
                  "Profile target differs from Phase 383")
            width, height = spec["size"]
            fx, fy, cx, cy = map(float, arrays["intrinsics"][slot])
            view = SimpleNamespace(W=width, H=height, W2C=mx.array(arrays["W2C"][slot]), fx=fx, fy=fy, cx=cx, cy=cy)
            target = mx.array(pixels.astype(np.float32) / np.float32(255))
            mx.eval(params, target, view.W2C)
            prepared_cases.append((target, view))

    cases = []
    for index, ((target, view), witness) in enumerate(zip(prepared_cases, proof["cases"], strict=True)):
        case = witness["case"]
        start_resources = resource(mx)
        observations, diagnostic_rows = [], []
        expected = witness["output_signatures"]
        exact_cotangents = True
        for diagnostic, count in ((False, FULL_SAMPLES), (True, DIAGNOSTIC_SAMPLES)):
            for sample in range(-WARM, count):
                if index == 0:
                    session = DirectionalShapeSession(params, identity, PopulationPolicy(**POLICY),
                                                      spec["sampler_order"], spec["seed"])
                else:
                    session = DirectionalShapeSession.load(prior_paths["active"], identity)
                check(session.steps == index and not session.edits and session.next_view() == job["slots"][index],
                      "Profile fresh state or next camera differs")
                prior_cost.materialize(mx, session)
                before = memory(mx)
                mx.reset_peak_memory()
                start = perf_counter_ns()
                if diagnostic:
                    outputs, spans, cotangent_exact = instrument(mx, session, target, view)
                else:
                    outputs = session.step(target, view)
                    prior_cost.materialize(mx, session, outputs)
                duration = perf_counter_ns() - start
                after = memory(mx)
                check(session.steps == index + 1 and session.last_edit is None and
                      prior_cost.step_signature(outputs, session) == expected,
                      "Native profile step differs from Phase 383")
                row = dict(sample=sample + 1 if sample >= 0 else sample + WARM + 1, warmup=sample < 0,
                           update_ns=duration, allocator_before=before, allocator_after=after)
                if diagnostic:
                    check(set(ROUTING_STAGES) <= spans.keys() and all(len(values) == 1 for name, values in spans.items()
                          if name != "adam_apply_fenced"), "Diagnostic stage call counts differ")
                    if case == "active":
                        check({"explicit_second_projection_vjp", "directional_pullback"} <= spans.keys(),
                              "Active projection and pullback stages were absent")
                    else:
                        check(not ({"explicit_second_projection_vjp", "directional_pullback"} & spans.keys()),
                              "Ordinary case unexpectedly took active projection or pullback")
                    diagnostic_rows.append(dict(row, stage_calls_ns=spans, detached_loss_cotangent_exact=cotangent_exact))
                    exact_cotangents &= cotangent_exact
                else:
                    observations.append(row)
                if sample == count - 1:
                    endpoint = evidence / f"{case}-{'instrumented' if diagnostic else 'full'}.splat"
                    session.save(endpoint)
                    check(prior_cost.compare_checkpoints(codec, {"baseline": prior_paths[case], "fork": endpoint},
                          identity, expected) == witness["checkpoint_sha256"], "Profile endpoint checkpoint differs")
                del outputs, session
        kept = [row for row in diagnostic_rows if not row["warmup"]]
        stage_times = {name: distribution([sum(row["stage_calls_ns"][name]) for row in kept])
                       for name in kept[0]["stage_calls_ns"]}
        cases.append(dict(case=case, camera=witness["camera"], initial_step=index, exact_phase383=True,
                          checkpoint_sha256=witness["checkpoint_sha256"], output_signatures=expected,
                          full_step=distribution([row["update_ns"] for row in observations if not row["warmup"]]),
                          full_step_samples=observations, diagnostic_samples=diagnostic_rows,
                          diagnostic_stages=stage_times, detached_loss_cotangent_exact=exact_cotangents,
                          phase383_baseline_median_ms=witness["median_ms"]["baseline"],
                          resources=[start_resources, resource(mx)]))

    warranted, reason = room_routing(cases) if job["scene"] == "kitchen" else (
        False, "Room is the optional confirmation scene.")
    return dict(scene=job["scene"], cases=cases, exact_gate=True, phase383_report_sha256=REPORT_SHA,
                full_step_samples_per_case=FULL_SAMPLES, diagnostic_samples_per_case=DIAGNOSTIC_SAMPLES,
                prepared_target_reads=2, raw_reads=0, dev_reads=0, final_reads=0,
                room_confirmation_warranted=warranted, routing_reason=reason,
                diagnostic_scope="Separately fenced, overlapping diagnostic components are non-additive. "
                "The ordinary outer projection VJP is fused into training autodiff. Active explicit recomputation "
                "is separately observed. Loss plus image VJP overlaps the loss forward measurement; individual "
                "Adam fences alter batching. Instrumented iteration time includes the detached loss probe.")
