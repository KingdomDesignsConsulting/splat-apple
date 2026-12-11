"""Measure paired, synchronized v4 and projection-fork training steps."""
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from statistics import median, quantiles
import sys
from time import perf_counter_ns
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from qualification_common import HERE, digest
from run_phase164_dense import memory
from run_phase297_replay import check, resource
from run_phase334_kitchen_final import GPU_CEILING
import run_phase369_directional_restart as kitchen
import run_phase380_directional_room_restart as room
from run_phase382_fork_optimizer import FIELDS, FORK, FORK_SHA, PINS

STAGE = "383"
WORKLOAD = "projection-cost"
SCENES = ("kitchen", "room")
CASES = ("active", "ordinary")
CAMERAS = {"kitchen": ("train-0049", "train-0000"), "room": ("train-0138", "train-0168")}
ACTIVE_ROWS = {"kitchen": [713], "room": [298, 2209]}
ACTIVE_WORK = {"kitchen": [[1, 310]], "room": [[32, 37032]]}
ROUTES = ("baseline", "fork")
WARM_PAIRS = 2
PAIRS = 12
LIMITS = {"active": 0.98, "ordinary": 1.02}
SOURCES = (
    "phase383_projection_cost.py", FORK, *PINS, kitchen.FIXTURE, room.FIXTURE,
    "run_phase369_directional_restart.py", "run_phase380_directional_room_restart.py",
    "run_phase382_fork_optimizer.py", "run_phase164_dense.py", "run_phase297_replay.py",
    "../../../../mlx_gs/prepared_train.py", "../../../../mlx_gs/prepared_train_streamed.py",
    "../../../../mlx_gs/training/adaptive_session.py", "../../../../mlx_gs/training/training_session.py",
    "../../../../mlx_gs/training/practical_session.py", "../../../../mlx_gs/training/practical_checkpoint.py",
    "../../../../mlx_gs/training/directional_identity.py", "../../../../mlx_gs/training/deterministic_shape.py",
    "../../../../mlx_gs/training/bounded_tiles_keyfix.py", "../../../../mlx_gs/training/separable_loss.py",
)


def fixture(scene):
    if scene == "kitchen":
        descriptor, storage, spec, proof = kitchen.inputs()
        return descriptor, storage, spec, proof["descriptor_sha256"]
    check(scene == "room", "Unknown paired cost scene")
    descriptor, storage, spec = room.inputs()
    return descriptor, storage, spec, room.V4


def jobs():
    check(GPU_CEILING == 15 and digest(HERE / FORK) == FORK_SHA and
          all(digest(HERE / name) == sha for name, sha in PINS.items()),
          "Frozen projection fork, baseline source or GPU ceiling differs")
    result = []
    for block, scene in enumerate(SCENES, start=4):
        _, _, spec, identity = fixture(scene)
        slots = spec["sampler_order"][:2]
        check(tuple(spec["views"][slot]["id"] for slot in slots) == CAMERAS[scene],
              "Frozen paired cost camera order differs")
        width, height = spec["size"]
        result.append(dict(stage=STAGE, kind="real", workload=WORKLOAD, density=f"4096x{width}x{height}",
                           block=block, mode=scene, scene=scene, seed=spec["seed"], gpu_ceiling=GPU_CEILING,
                           descriptor_sha256=identity, prepared_sha256=spec["prepared_sha256"],
                           slots=slots, cameras=list(CAMERAS[scene])))
    return result


def array_signature(value):
    array = np.asarray(value)
    check(np.isfinite(array).all(), "Nonfinite paired training output")
    return dict(shape=list(array.shape), dtype=array.dtype.str, sha256=sha256(array.tobytes()).hexdigest())


def step_signature(outputs, session):
    loss, rgb, gradients = outputs
    fields = {name: array_signature(value) for name, value in dict(loss=loss, rgb=rgb, **gradients).items()}
    state = dict(ids=session.ids, parents=session.parents, score=session.score,
                 observations=session.observations)
    optimizer = {}
    for name, adam in session.optimizers.items():
        state[f"parameter_{name}"] = session.params[name]
        state[f"m_{name}"] = adam.state[name]["m"]
        state[f"v_{name}"] = adam.state[name]["v"]
        optimizer[name] = {key: array_signature(adam.state[key]) for key in ("step", "learning_rate")}
    check(len(fields) == 7 and len(state) == 19, "Unexpected paired training state layout")
    return dict(fields=fields, tensors={key: array_signature(value) for key, value in state.items()},
                optimizer=optimizer, runtime=dict(identity=session.identity, steps=session.steps,
                policy=asdict(session.policy), sampler_order=list(session.sampler_order), seed=session.seed,
                next_id=session.next_id, edits=session.edits, rng=session.rng.bit_generator.state))


def materialize(mx, session, outputs=()):
    mx.eval(outputs, session.params, session.score, session.observations,
            [optimizer.state for optimizer in session.optimizers.values()])


def observed_update(update, session, directional):
    masks, pullback_masks, worklists = [], [], []
    eligibility = directional.eligibility
    pullback = directional.pullback
    worklist = directional._selected_worklist

    def observe_eligibility(*args, **kwargs):
        value = eligibility(*args, **kwargs)
        masks.append(value)
        return value

    def observe_pullback(*args, **kwargs):
        value = pullback(*args, **kwargs)
        pullback_masks.append(value[0])
        return value

    def observe_worklist(*args, **kwargs):
        value = worklist(*args, **kwargs)
        worklists.append([len(value[0]), int(value[3])])
        return value

    with (patch.object(directional, "eligibility", observe_eligibility),
          patch.object(directional, "pullback", observe_pullback),
          patch.object(directional, "_selected_worklist", observe_worklist)):
        outputs = update(session)
    return outputs, dict(eligibility=[np.flatnonzero(np.asarray(mask)).tolist() for mask in masks],
                         pullback=[np.flatnonzero(np.asarray(mask)).tolist() for mask in pullback_masks],
                         worklists=worklists)


def compare_checkpoints(codec, paths, identity, expected):
    baseline, fork = (paths[route] for route in ROUTES)
    header, arrays = codec.load(baseline, identity)
    fork_header, fork_arrays = codec.load(fork, identity)
    check(header == fork_header and baseline.read_bytes() == fork.read_bytes() and
          len(arrays) == len(fork_arrays) == 19 and arrays.keys() == fork_arrays.keys() and
          all(value.tobytes() == fork_arrays[name].tobytes() for name, value in arrays.items()) and
          {name: array_signature(value) for name, value in arrays.items()} == expected["tensors"],
          "Paired cost decoded or full checkpoint bytes differ")
    return digest(baseline)


def measure_case(mx, job, case, case_index, fresh, update, directional, directory, codec, identity):
    before = resource(mx)
    proof, paths, branch = {}, {}, {}
    active_rows = ACTIVE_ROWS[job["scene"]] if case == "active" else []
    active_work = ACTIVE_WORK[job["scene"]] if case == "active" else []
    expected_branch = dict(eligibility=[active_rows], pullback=[active_rows] if active_rows else [],
                           worklists=active_work)
    for route in ROUTES:
        session = fresh(route)
        outputs, branch[route] = observed_update(update, session, directional)
        proof[route] = step_signature(outputs, session)
        paths[route] = directory / f"{case}-{route}.splat"
        session.save(paths[route])
        memory(mx)
        del outputs, session
    check(all(value == expected_branch for value in branch.values()),
          "Paired cost camera did not exercise its declared directional branch")
    check(proof["baseline"] == proof["fork"], "Untimed paired training fields or optimizer state differ")
    checkpoint = compare_checkpoints(codec, paths, identity, proof["baseline"])

    warm_samples, samples = [], []
    for index in range(-WARM_PAIRS, PAIRS):
        order = ROUTES if (index + case_index + job["block"]) % 2 == 0 else ROUTES[::-1]
        observations = {}
        for route in order:
            session = fresh(route)
            allocator_before = memory(mx)
            mx.reset_peak_memory()
            start = perf_counter_ns()
            outputs = update(session)
            duration = perf_counter_ns() - start
            allocator_after = memory(mx)
            check(duration > 0 and session.steps == case_index + 1 and session.last_edit is None,
                  "Paired cost measured an unexpected training step")
            check(step_signature(outputs, session) == proof[route],
                  "Warm or measured training output drifted from the exact untimed state")
            observations[route] = dict(update_ns=duration, allocator_before=allocator_before,
                                       allocator_after=allocator_after)
            del outputs, session
        if index < 0:
            warm_samples.append(dict(pair=index + WARM_PAIRS + 1, order=list(order), observations=observations))
        else:
            samples.append(dict(pair=index + 1, order=list(order), observations=observations))

    durations = {route: [row["observations"][route]["update_ns"] for row in samples] for route in ROUTES}
    ratios = [fork / baseline for baseline, fork in zip(durations["baseline"], durations["fork"], strict=True)]
    return dict(case=case, camera=job["cameras"][case_index], initial_step=case_index,
                median_ms={route: median(values) / 1e6 for route, values in durations.items()},
                p90_ms={route: quantiles(values, n=10, method="inclusive")[-1] / 1e6
                        for route, values in durations.items()},
                median_paired_ratio=median(ratios), p90_paired_ratio=quantiles(ratios, n=10, method="inclusive")[-1],
                paired_ratios=ratios,
                median_ratio_limit=LIMITS[case], cost_gate=median(ratios) <= LIMITS[case],
                exact_gate=True, observed_branch=branch, output_signatures=proof["baseline"],
                checkpoint_sha256=checkpoint, checkpoint_fields=19, warm_pairs=WARM_PAIRS,
                warm_pair_samples=warm_samples,
                raw_pairs=samples, resources=[before, resource(mx)])


def execute(mx, job, directory):
    from mlx_gs.prepared_train import POLICY
    from mlx_gs.prepared_train_streamed import open_prepared
    from mlx_gs.training import directional_mean, practical_checkpoint as codec
    from mlx_gs.training.deterministic_shape_directional import DirectionalShapeSession
    from mlx_gs.training.directional_identity import checkpoint_identity
    from mlx_gs.training.practical_session import PopulationPolicy

    sys.path.insert(0, str(HERE / "phase291_320"))
    from phase381_projection_fork import render

    class ForkSession(DirectionalShapeSession):
        def _render(self, params, camera):
            return render(params, camera, directional=True)

    check(job in jobs(), "Unexpected paired cost job")
    descriptor, storage, spec, raw = fixture(job["scene"])
    identity = checkpoint_identity(raw)
    cases, target_hashes, inputs = [], {}, []
    with open_prepared(descriptor, raw, storage) as (checked, prepared):
        check(checked == spec, "Prepared paired fixture differs")
        params = {field: mx.array(prepared[field]) for field in FIELDS}
        width, height = spec["size"]
        for case, slot in zip(CASES, job["slots"], strict=True):
            pixels = prepared["targets"][slot]
            target_hashes[case] = array_signature(pixels)["sha256"]
            target = mx.array(pixels.astype(np.float32) / np.float32(255))
            fx, fy, cx, cy = map(float, prepared["intrinsics"][slot])
            camera = SimpleNamespace(W=width, H=height, W2C=mx.array(prepared["W2C"][slot]),
                                     fx=fx, fy=fy, cx=cx, cy=cy)
            mx.eval(target, camera.W2C)
            inputs.append((target, camera))
        mx.eval(params)

    initial_params = {name: array_signature(value) for name, value in params.items()}
    sessions = dict(baseline=DirectionalShapeSession, fork=ForkSession)
    policy = PopulationPolicy(**POLICY)
    evidence = Path(directory) / f"cost-{job['scene']}.private"
    evidence.mkdir(mode=0o700)
    restart = evidence / "active-baseline.splat"
    for case_index, (case, (target, camera)) in enumerate(zip(CASES, inputs, strict=True)):
        def fresh(route):
            cls = sessions[route]
            if case == "active":
                session = cls(dict(params), identity, policy, spec["sampler_order"], spec["seed"])
                check(all(name not in optimizer.state for name, optimizer in session.optimizers.items()),
                      "Fixture must start with uninitialized Adam moments")
            else:
                session = cls.load(restart, identity)
            check(session.steps == case_index and session.edits == 0 and
                  session.next_view() == job["slots"][case_index], "Paired state or sampler differs")
            materialize(mx, session)
            return session

        def update(session):
            outputs = session.step(target, camera)
            materialize(mx, session, outputs)
            return outputs

        cases.append(measure_case(mx, job, case, case_index, fresh, update, directional_mean,
                                  evidence, codec, identity))
    check({name: array_signature(value) for name, value in params.items()} == initial_params,
          "Paired steps mutated the shared initial parameters")
    return dict(scene=job["scene"], cases=cases, initial_parameter_signatures=initial_params,
                target_sha256=target_hashes, exact_gate=all(row["exact_gate"] for row in cases),
                cost_gate=all(row["cost_gate"] for row in cases),
                prepared_target_reads=2, raw_reads=0, dev_reads=0, final_reads=0)


def summarize(results):
    scenes = {row["scene"]: row for row in results}
    check(len(results) == len(SCENES) and set(scenes) == set(SCENES), "Incomplete paired cost matrix")
    exact, cost = True, True
    for scene, record in scenes.items():
        check(tuple(row["case"] for row in record["cases"]) == CASES and
              tuple(row["camera"] for row in record["cases"]) == CAMERAS[scene],
              "Paired cost cases or cameras differ")
        for case in record["cases"]:
            warm = case["warm_pair_samples"]
            pairs = case["raw_pairs"]
            check(len(warm) == WARM_PAIRS and [pair["pair"] for pair in warm] == list(range(1, WARM_PAIRS + 1)),
                  "Warm paired cost sample count differs")
            check(len(pairs) == PAIRS and [pair["pair"] for pair in pairs] == list(range(1, PAIRS + 1)),
                  "Measured paired cost sample count differs")
            ordered = warm + pairs
            check({tuple(pair["order"]) for pair in ordered} == {ROUTES, ROUTES[::-1]} and
                  all(a["order"] == b["order"][::-1] for a, b in zip(ordered[:-1], ordered[1:], strict=True)),
                  "Measured paired cost route orders are unbalanced")
            ratios = [pair["observations"]["fork"]["update_ns"] / pair["observations"]["baseline"]["update_ns"]
                      for pair in pairs]
            accepted = median(ratios) <= LIMITS[case["case"]]
            check(ratios == case["paired_ratios"] and median(ratios) == case["median_paired_ratio"] and
                  accepted == case["cost_gate"], "Paired cost summary differs from raw durations")
            exact &= case["exact_gate"]
            cost &= accepted
    return dict(scenes=scenes, exact_gate=exact, cost_gate=cost,
                integration_screen=exact and cost, median_ratio_limits=LIMITS)
