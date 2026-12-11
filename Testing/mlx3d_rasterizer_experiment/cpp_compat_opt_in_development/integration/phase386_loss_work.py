"""Attribute the v4 loss cost and screen exact prepared loss weights."""
from hashlib import sha256
import json
import os
from pathlib import Path
from statistics import median
from time import perf_counter_ns
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import phase383_projection_cost as cost
import phase384_v4_profile as profile
from qualification_common import HERE, digest
from run_phase164_dense import memory
from run_phase297_replay import check, resource
from run_phase334_kitchen_final import GPU_CEILING

STAGE = "386"
WORKLOAD = "loss-work"
WARM = 2
SAMPLES = 12
DIAGNOSTIC_SAMPLES = 7
COST_LIMIT = 0.98
CANDIDATE = "phase291_320/phase386_loss_candidate.py"
PROFILE_PINS = {
    "kitchen": "8a023b9763d3cf3cba70a86de96035f3e685f56eba97fa7897b71dd041b84a78",
    "room": "c3edc053e43d71a4a1dfe8412df93643192b8724c5ecb4140003ec6df3d3baea",
}
ROUTES = ("baseline", "candidate")
SOURCES = tuple(dict.fromkeys(("phase386_loss_work.py", CANDIDATE, *profile.SOURCES,
                              "../../../../mlx_gs/training/losses.py")))


def binding(scene):
    state = profile.prior_binding(scene)
    _, _, _, identity, previous, proof, prior_paths, _ = state
    from mlx_gs.training import practical_checkpoint as codec

    report_path = Path(os.environ[f"PHASE386_P384_{scene.upper()}_REPORT"]).resolve(strict=True)
    raw = report_path.read_bytes()
    check(sha256(raw).hexdigest() == PROFILE_PINS[scene], "Frozen v4 profile report differs")
    report = json.loads(raw)
    check(report["status"] == "PASS" and report["phase"] == "384" and report["executed_verified"] == 1 and
          report["reused"] == 0 and report["peak_admitted_pct"] <= GPU_CEILING, "Prior native v4 profile differs")
    worker, = report["workers"]
    checkpoint = worker["checkpoint"]
    directory = report_path.with_name(report_path.stem + "_artifacts")
    base = directory / worker["name"]
    native_receipt = base.with_suffix(".json")
    result = report["matrix"]
    check(result == worker["result"]["result"] and result["scene"] == scene and result["exact_gate"] and
          result["phase383_report_sha256"] == profile.REPORT_SHA and
          worker["result"]["job"]["descriptor_sha256"] == previous["descriptor_sha256"] and
          checkpoint["gate"]["ceiling"] == GPU_CEILING == 15 and checkpoint["free_memory_pct"] >= 20 and
          checkpoint["returncode"] == 0 and digest(native_receipt) == checkpoint["report_sha"] and
          json.loads(native_receipt.read_bytes()) == worker["result"] and
          digest(base.with_suffix(".log")) == checkpoint["log_sha"] and
          json.loads(base.with_suffix(".checkpoint.json").read_bytes()) == checkpoint and
          json.loads((directory / "manifest.json").read_bytes()) == checkpoint["manifest"] == report["manifest"] and
          digest(HERE / "phase384_v4_profile.py") == report["manifest"]["scripts"]["phase384_v4_profile.py"],
          "Frozen Phase 384 receipt, resource or source binding differs")
    for row, witness in zip(result["cases"], proof["cases"], strict=True):
        name = witness["case"]
        check(row["exact_phase383"] and row["case"] == name and row["camera"] == witness["camera"] and
              row["output_signatures"] == witness["output_signatures"] and
              row["checkpoint_sha256"] == witness["checkpoint_sha256"], "Archived v4 profile signatures differ")
        for route in ("full", "instrumented"):
            observed = directory / f"profile-{scene}.private" / f"{name}-{route}.splat"
            check(cost.compare_checkpoints(codec, {"baseline": prior_paths[name], "fork": observed}, identity,
                  witness["output_signatures"]) == witness["checkpoint_sha256"], "Archived v4 profile state differs")
    return state, checkpoint["report_sha"]


def jobs():
    result = []
    for block, scene in enumerate(cost.SCENES):
        state, worker_sha = binding(scene)
        previous, proof = state[4:6]
        result.append(dict(stage=STAGE, kind="real", workload=WORKLOAD, mode=scene, scene=scene, block=block,
                           density=previous["density"], seed=previous["seed"], cameras=previous["cameras"],
                           slots=previous["slots"], gpu_ceiling=GPU_CEILING,
                           phase383_report_sha256=profile.REPORT_SHA, phase384_report_sha256=PROFILE_PINS[scene],
                           phase384_worker_sha256=worker_sha, descriptor_sha256=previous["descriptor_sha256"],
                           prepared_sha256=previous["prepared_sha256"],
                           checkpoint_sha256={row["case"]: row["checkpoint_sha256"] for row in proof["cases"]}))
    return result


def loss_vjp(mx, loss, image, target):
    value, upstream = mx.value_and_grad(lambda rgb: loss(rgb, target))(image)
    mx.eval(value, upstream)
    return value, upstream


def signature(pair):
    return [cost.array_signature(value) for value in pair]


def stage_probe(mx, image, target):
    """Fence each frozen objective subgraph and its actual MLX input pullback."""
    from mlx_gs.training.losses import gaussian_kernel

    times = {}

    def timed(name, action, *inputs):
        mx.eval(inputs)
        start = perf_counter_ns()
        value = action()
        mx.eval(value)
        times[name] = perf_counter_ns() - start
        return value

    def weights():
        window = gaussian_kernel(11, 1.5)
        return mx.tile(window[None, None, :, None], (3, 1, 1, 1)), mx.tile(window[None, :, None, None], (3, 1, 1, 1))

    horizontal, vertical = timed("gaussian_tiled_weights", weights)

    def pack(rgb):
        return mx.stack([rgb, target, mx.square(rgb), mx.square(target), rgb * target])

    def horizontal_conv(values):
        return mx.conv2d(values, horizontal, padding=(0, 5), groups=3)

    def vertical_conv(values):
        return mx.conv2d(values, vertical, padding=(5, 0), groups=3)

    def reduce(rgb, moments):
        mean, target_mean, second, target_second, cross = moments
        m1, m2, product = mx.square(mean), mx.square(target_mean), mean * target_mean
        numerator = (2 * product + .01**2) * (2 * (cross - product) + .03**2)
        denominator = (m1 + m2 + .01**2) * (second - m1 + target_second - m2 + .03**2)
        return .8 * mx.mean(mx.abs(rgb - target)) + .2 * (1 - mx.mean(numerator / denominator))

    moments_in = timed("pointwise_pack_forward", lambda: pack(image), image, target)
    h = timed("horizontal_conv_forward", lambda: horizontal_conv(moments_in), moments_in, horizontal)
    moments = timed("vertical_conv_forward", lambda: vertical_conv(h), h, vertical)
    seed = mx.array(1, dtype=mx.float32)
    loss = timed("pointwise_objective_forward", lambda: reduce(image, moments), image, moments)

    def pull(name, function, primals, cotangent):
        # Return only the VJP outputs so a separately lazy recomputed primal is not fenced.
        return timed(name, lambda: mx.vjp(function, primals, [cotangent])[1], primals, cotangent)

    direct, d_moments = pull("pointwise_objective_vjp", reduce, [image, moments], seed)
    d_h, = pull("vertical_conv_input_vjp", vertical_conv, [h], d_moments)
    d_stack, = pull("horizontal_conv_input_vjp", horizontal_conv, [moments_in], d_h)
    indirect, = pull("pointwise_pack_vjp", pack, [image], d_stack)
    combined = timed("pointwise_image_gradient_merge", lambda: direct + indirect, direct, indirect)
    return (loss, combined), times


def diagnose(mx, baseline, image, target, golden):
    intact, decomposed, split_signatures = [], [], []
    for sample in range(-WARM, DIAGNOSTIC_SAMPLES):
        mx.eval(image, target)
        start = perf_counter_ns()
        result = loss_vjp(mx, baseline, image, target)
        duration = perf_counter_ns() - start
        reported, stage_times = stage_probe(mx, image, target)
        sig = signature(reported)
        bound = signature(result)
        check(bound == golden, "Intact loss or image VJP differs from actual v4 training")
        is_warm = sample < 0
        intact.append(dict(warmup=is_warm, elapsed_ns=duration))
        decomposed.append(dict(warmup=is_warm, times_ns=stage_times, loss_exact=sig[0] == bound[0],
                               cotangent_exact=sig[1] == bound[1], allocator=memory(mx)))
        split_signatures.append(sig)
    raw = [row["times_ns"] for row in decomposed if not row["warmup"]]
    return dict(intact_loss_image_vjp=profile.distribution([row["elapsed_ns"] for row in intact if not row["warmup"]]),
                intact_samples=intact, stage_samples=decomposed,
                stage_distribution={name: profile.distribution([row[name] for row in raw]) for name in raw[0]},
                stage_output_signatures=split_signatures,
                split_exact=all(row["loss_exact"] and row["cotangent_exact"] for row in decomposed),
                scope="Independently fenced native convolution calls and input VJPs on the frozen moment "
                "decomposition. Stage times include their own Python and fence costs and are non-additive.")


def observed_step(mx, keyfix, session, target, camera, loss):
    backward = keyfix._backward
    seen = []

    def observe(primals, cotangent, *args, **kwargs):
        seen.append(cotangent)
        return backward(primals, cotangent, *args, **kwargs)

    with patch.object(keyfix, "_backward", observe), patch.object(keyfix, "loss_for", loss):
        outputs = session.step(target, camera)
    cost.materialize(mx, session, outputs)
    check(len(seen) == 1, "Expected one actual raster upstream image cotangent")
    return outputs, seen[0]


def timed_pairs(mx, keyfix, fresh, case_index, job, target, camera, losses, expected):
    warm, measured = [], []
    for sample in range(-WARM, SAMPLES):
        order = ROUTES if (sample + case_index + job["block"]) % 2 == 0 else ROUTES[::-1]
        observations = {}
        for route in order:
            session = fresh()
            before = memory(mx)
            mx.reset_peak_memory()
            with patch.object(keyfix, "loss_for", losses[route]):
                start = perf_counter_ns()
                outputs = session.step(target, camera)
                cost.materialize(mx, session, outputs)
                elapsed = perf_counter_ns() - start
            after = memory(mx)
            check(elapsed > 0 and session.last_edit is None and cost.step_signature(outputs, session) == expected,
                  "Timed v4 loss or optimizer state drifted")
            observations[route] = dict(elapsed_ns=elapsed, allocator_before=before, allocator_after=after)
            del outputs, session
        output = warm if sample < 0 else measured
        output.append(dict(pair=len(output) + 1, order=list(order), observations=observations))
    by_route = {name: [row["observations"][name]["elapsed_ns"] for row in measured] for name in ROUTES}
    ratios = [b / a for a, b in zip(by_route["baseline"], by_route["candidate"], strict=True)]
    return dict(warm_pairs=warm, measured_pairs=measured, paired_ratios=ratios, median_paired_ratio=median(ratios),
                p90_paired_ratio=profile.distribution(ratios)["p90_ms"] * 1e6,
                route_time={name: profile.distribution(values) for name, values in by_route.items()},
                limit=COST_LIMIT, cost_gate=median(ratios) <= COST_LIMIT)


def execute(mx, job, directory):
    from mlx_gs.prepared_train import POLICY
    from mlx_gs.prepared_train_streamed import open_prepared
    from mlx_gs.training import deterministic_shape_keyfix as keyfix, practical_checkpoint as codec
    from mlx_gs.training.deterministic_shape_directional import DirectionalShapeSession
    from mlx_gs.training.practical_session import PopulationPolicy
    from phase291_320.phase386_loss_candidate import make_loss

    check(job in jobs(), "Unexpected native loss comparison job")
    state, _ = binding(job["scene"])
    descriptor, storage, spec, identity, _, proof, prior_paths, _ = state
    evidence = Path(directory) / f"loss-{job['scene']}.private"
    evidence.mkdir(mode=0o700)
    prepared = []
    with open_prepared(descriptor, job["descriptor_sha256"], storage) as (observed, arrays):
        check(observed == spec and {key: cost.array_signature(arrays[key]) for key in cost.FIELDS} ==
              proof["initial_parameter_signatures"], "Frozen loss preparation differs")
        params = {key: mx.array(arrays[key]) for key in cost.FIELDS}
        for name, slot in zip(cost.CASES, job["slots"], strict=True):
            pixels = arrays["targets"][slot]
            check(cost.array_signature(pixels)["sha256"] == proof["target_sha256"][name], "Frozen loss target differs")
            width, height = spec["size"]
            fx, fy, cx, cy = map(float, arrays["intrinsics"][slot])
            camera = SimpleNamespace(W=width, H=height, W2C=mx.array(arrays["W2C"][slot]), fx=fx, fy=fy, cx=cx, cy=cy)
            target = mx.array(pixels.astype(np.float32) / np.float32(255))
            mx.eval(params, target, camera.W2C)
            prepared.append((target, camera))

    cases = []
    baseline = keyfix.loss_for
    start = perf_counter_ns()
    candidate = make_loss()
    setup_ns = perf_counter_ns() - start
    weight_bytes = candidate.persistent_weight_bytes
    check(setup_ns > 0 and weight_bytes == 264, "Unexpected candidate weight provisioning")
    for index, ((target, camera), witness) in enumerate(zip(prepared, proof["cases"], strict=True)):
        begin = resource(mx)
        name = witness["case"]
        expected = witness["output_signatures"]

        def fresh():
            if index == 0:
                session = DirectionalShapeSession(params, identity, PopulationPolicy(**POLICY),
                                                  spec["sampler_order"], spec["seed"])
            else:
                session = DirectionalShapeSession.load(prior_paths["active"], identity)
            check(session.steps == index and not session.edits and session.next_view() == job["slots"][index],
                  "Loss trial pre-step state or sampler differs")
            cost.materialize(mx, session)
            return session

        baseline_session = fresh()
        outputs, upstream = observed_step(mx, keyfix, baseline_session, target, camera, baseline)
        baseline_signature = cost.step_signature(outputs, baseline_session)
        observed_loss = signature((outputs[0], upstream))
        check(baseline_signature == expected and baseline_session.last_edit is None, "Baseline loss state drifted")
        baseline_path = evidence / f"{name}-baseline.splat"
        baseline_session.save(baseline_path)
        check(cost.compare_checkpoints(codec, {"baseline": prior_paths[name], "fork": baseline_path}, identity,
              expected) == witness["checkpoint_sha256"], "Actual baseline checkpoint differs from Phase 383")
        image = mx.stop_gradient(outputs[1])
        diagnostics = diagnose(mx, baseline, image, target, observed_loss)
        diagnostics["baseline_actual_loss_cotangent"] = observed_loss
        baseline_samples = {"loss": np.asarray(outputs[0]), "image": np.asarray(outputs[1]),
                            "cotangent": np.asarray(upstream),
                            **{key: np.asarray(value) for key, value in outputs[2].items()}}
        del outputs, upstream, baseline_session

        candidate_values = {}
        try:
            isolated = signature(loss_vjp(mx, candidate, image, target))
            session = fresh()
            outputs, upstream = observed_step(mx, keyfix, session, target, camera, candidate)
            candidate_signature = cost.step_signature(outputs, session)
            actual = signature((outputs[0], upstream))
            candidate_path = evidence / f"{name}-candidate.splat"
            session.save(candidate_path)
            candidate_head, candidate_tensors = codec.load(candidate_path, identity)
            baseline_head, baseline_tensors = codec.load(baseline_path, identity)
            matches = {key: cost.array_signature(value) == cost.array_signature(candidate_tensors[key])
                       for key, value in baseline_tensors.items()}
            gates = dict(isolated_loss_cotangent=isolated == observed_loss, actual_loss_cotangent=actual == observed_loss,
                         actual_output_fields={key: value == candidate_signature["fields"][key]
                                               for key, value in expected["fields"].items()},
                         actual_optimizer=candidate_signature == expected and session.last_edit is None,
                         checkpoint_bytes=baseline_path.read_bytes() == candidate_path.read_bytes(),
                         checkpoint_header=baseline_head == candidate_head, checkpoint_tensors=matches)
            exact = (gates["isolated_loss_cotangent"] and gates["actual_loss_cotangent"] and
                     all(gates["actual_output_fields"].values()) and gates["actual_optimizer"] and
                     gates["checkpoint_bytes"] and gates["checkpoint_header"] and len(matches) == 19 and all(matches.values()))
            candidate_values = dict(exact_gate=exact, gates=gates, output_signatures=candidate_signature,
                                    actual_loss_cotangent=actual, isolated_loss_cotangent=isolated,
                                    checkpoint_sha256=digest(candidate_path))
            if not exact:
                candidate_samples = {"loss": np.asarray(outputs[0]), "image": np.asarray(outputs[1]),
                                     "cotangent": np.asarray(upstream),
                                     **{key: np.asarray(value) for key, value in outputs[2].items()}}
                path = evidence / f"{name}-mismatch.npz"
                with path.open("xb") as stream:
                    np.savez(stream, **{f"{route}_{field}": value for route, samples in
                                       (("baseline", baseline_samples), ("candidate", candidate_samples))
                                       for field, value in samples.items()})
                candidate_values["mismatch_sha256"] = digest(path)
            del outputs, upstream, session
        except FloatingPointError as exc:
            candidate_values = dict(exact_gate=False, failure=str(exc))
        timing = timed_pairs(mx, keyfix, fresh, index, job, target, camera,
                             dict(baseline=baseline, candidate=candidate), expected) if candidate_values["exact_gate"] else None
        cases.append(dict(case=name, camera=witness["camera"], baseline_checkpoint_sha256=digest(baseline_path),
                          diagnostic=diagnostics, candidate=candidate_values, timing=timing,
                          exact_gate=candidate_values["exact_gate"], cost_gate=bool(timing and timing["cost_gate"]),
                          resources=[begin, resource(mx)]))
    return dict(scene=job["scene"], cases=cases, exact_gate=all(row["exact_gate"] for row in cases),
                cost_gate=all(row["cost_gate"] for row in cases),
                candidate_provisioning=dict(prepared_once=True, elapsed_ns=setup_ns, persistent_tensors=2,
                                            payload_bytes=weight_bytes, included_in_warm_step_timings=False),
                prepared_target_reads=2, raw_reads=0, dev_reads=0, final_reads=0)
