"""Run the isolated Phase 401 Kitchen tile-liveness experiment on guarded M4."""

from contextlib import nullcontext
from hashlib import sha256
import json
import os
from pathlib import Path
from statistics import median, quantiles
import sys
from time import perf_counter_ns, sleep
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import phase191_training_lease as training_lease
import phase383_projection_cost as cost
import phase384_v4_profile as profile
import phase399_raster_backward_profile as previous
import run_phase181_matched_capacity as admission
from phase138_checkpoint import hash_inventory
from phase140_gpu_lease import require_inherited_lease
from phase147_evidence import indexed
from phase291_320 import phase401_raster_subgroup_liveness as candidate
from qualification_common import HERE, command, digest, invariants, inventory, metadata, write_report
from run_phase164_dense import memory, parser
from run_phase231_foundation import campaign
from run_phase297_replay import check, resource
from run_phase334_kitchen_final import GPU_CEILING, shared_admission

STAGE = "401"
WORKLOAD = "kitchen-tile-liveness"
P399_SHA = "9af9ad9b0c98106454a9605ac3ce6e1c210535ce8214d910e815cc4c8ffb3720"
WHEELS = "phase291_320/wheels.json"
ROUTES = ("baseline", "candidate")
WARM = 2
PAIRS = 12
RATIO_LIMIT = .98
SOURCES = tuple(dict.fromkeys((*candidate.SOURCES, *previous.SOURCES, "run_phase399_raster_backward_profile.py",
                              "run_phase386_loss_work.py", "run_phase181_matched_capacity.py", WHEELS)))


def inputs():
    from mlx_gs.training import practical_checkpoint as codec

    attribution = candidate.require_attribution(P399_SHA)
    source, store, spec, identity, old_job, expected, paths, _ = profile.prior_binding("kitchen")
    report_path = Path(os.environ["PHASE401_P399_REPORT"]).resolve(strict=True)
    report = json.loads(report_path.read_bytes())
    p399 = report["matrix"]
    retained = report_path.with_name(report_path.stem + "_artifacts") / "profile-kitchen.private"
    for row, control in zip(p399["cases"], expected["cases"], strict=True):
        name = row["case"]
        check(row["camera"] == control["camera"] and row["output_signatures"] == control["output_signatures"] and
              cost.compare_checkpoints(codec, {"baseline": retained / f"{name}-full.splat",
                                             "fork": retained / f"{name}-instrumented.splat"},
                                      identity, control["output_signatures"]) == row["checkpoint_sha256"] ==
              control["checkpoint_sha256"], "Authentic Phase 399 starting-case state or output witness differs")
    return source, store, spec, identity, old_job, expected, paths, attribution


def jobs(stage):
    _, _, _, _, old, _, _, attribution = inputs()
    proof = candidate.cpu_preflight()
    check(stage == STAGE and GPU_CEILING == 15, "Unexpected Phase 401 or GPU ceiling")
    return [dict(old, stage=stage, workload=WORKLOAD, mode="deterministic-tile-only", block=0, scene="kitchen",
                 phase399_report_sha256=P399_SHA, phase399_worker_sha256=attribution["worker_sha256"],
                 tile_source_sha256=proof["candidate_tile_sha256"], liveness_source_sha256=proof["liveness_shader_sha256"])]


def raw_candidates(mx, stock, changed, args):
    total = args[4].size
    output = dict(inputs=args, output_shapes=[(total, 17)], output_dtypes=[mx.float32],
                  grid=((args[5].size - 1) * 256, 1, 1), threadgroup=(256, 1, 1))
    a, = stock(**output)
    b, = changed(**output)
    mx.eval(a, b)
    return np.asarray(a), np.asarray(b)


def exact_raw(left, right):
    return (left.shape == right.shape and left.dtype == right.dtype == np.float32 and
            np.isfinite(left).all() and np.isfinite(right).all() and left.tobytes() == right.tobytes())


def synthetic(mx, baseline, modified):
    from mlx_gs.training import deterministic_shape

    size = 17
    means = mx.array([[0., 0.], [0., 0.], [0., 0.], [16., 16.]], dtype=mx.float32)
    conics = np.tile(np.eye(2, dtype=np.float32), (4, 1, 1))
    conics[[0, 2, 3]] *= np.float32(1e-12)
    opacity = mx.array([[.002], [.010], [1.], [.010]], dtype=mx.float32)
    colors = mx.array([[.1, .2, .3], [.4, .5, .6], [.7, .8, .9], [.2, .8, .4]], dtype=mx.float32)
    ids = mx.array([0, 1] + [2] * 14 + [3, 3, 3], dtype=mx.int32)
    offsets = mx.array([0, 16, 17, 18, 19], dtype=mx.int32)
    spec = mx.array([size, size, 16], dtype=mx.uint32)
    cotangent = mx.array(np.linspace(-.17, .13, size * size * 3, dtype=np.float32).reshape(size, size, 3))
    factors = np.full((4, 36), .25, dtype=np.float32)
    factors[:, :5] = (1, 0, 1, 0, 1)
    clamped = mx.array([True, False, True, False])
    conic_array = mx.array(conics)
    args = [means, conic_array, opacity, colors, ids, offsets, cotangent, mx.array(factors), clamped, spec]
    original, experimental = raw_candidates(mx, baseline[1], modified[1], args)
    flags = candidate.liveness(mx, means, conic_array, opacity, ids, offsets, spec)
    expected = np.zeros((19, 8), dtype=np.uint16)
    expected[1, 0] = 1
    expected[2:11] = 1
    expected[16] = 1
    expected[17:19, 0] = 1
    flag_exact = flags["flags_sha256"] == candidate.source_hash(expected.tobytes())

    # Exercise the unchanged reducer on a float32 cancellation ordering witness.
    # The alternative order separating the cancelling values would produce +1.
    partials = np.zeros((5, 17), dtype=np.float32)
    partials[:, 0] = (2**24, -1, 1, -(2**24), 2)
    row_ids = np.array([0, 1, 0, 0, 1], dtype=np.int32)
    device_ids = mx.array(row_ids)
    device_order = mx.argsort((device_ids.astype(mx.uint64) << 32) | mx.arange(5, dtype=mx.uint64))
    summation_args = dict(inputs=[device_ids, device_order, mx.array(partials), mx.array([3, 5], dtype=mx.uint32)],
                          output_shapes=[(3, 17)], output_dtypes=[mx.float32], grid=(51, 1, 1), threadgroup=(51, 1, 1))
    reduced, = baseline[2](**summation_args)
    mx.eval(reduced)
    ordered = np.argsort(row_ids, kind="stable")
    serial = np.zeros((3, 17), dtype=np.float32)
    for index in ordered:
        serial[row_ids[index]] = np.add(serial[row_ids[index]], partials[index], dtype=np.float32)
    order_exact = np.array_equal(np.asarray(device_order), ordered)
    serial_exact = serial[0, 0] == 0 and serial[1, 0] == 1 and np.asarray(reduced).tobytes() == serial.tobytes()
    check(modified[0] is baseline[0] and modified[2] is baseline[2] and deterministic_shape._TILE_PIXELS == 256,
          "Synthetic witness changed frozen factor/reducer ownership")
    return dict(exact=exact_raw(original, experimental) and flag_exact and order_exact and serial_exact,
                partials_exact=exact_raw(original, experimental), positive_negative_partial=bool(
                    np.min(original) < 0 < np.max(original)), expected_flags_exact=flag_exact,
                packed_order_exact=order_exact, serial_cancellation_exact=serial_exact, liveness=flags,
                partials_sha256={"baseline": candidate.source_hash(original.tobytes()),
                                 "candidate": candidate.source_hash(experimental.tobytes())})


def observe(mx, shape, kernels, session, target, camera):
    inputs, outputs, reducer_order = [], [], []

    def tile(**kwargs):
        values = kernels[1](**kwargs)
        inputs.append(kwargs["inputs"])
        outputs.append(values[0])
        return values

    def reduce(**kwargs):
        reducer_order.append(kwargs["inputs"][1])
        return kernels[2](**kwargs)

    with patch.object(shape, "backward_kernels", new=lambda: (kernels[0], tile, reduce)):
        values = session.step(target, camera)
    cost.materialize(mx, session, values)
    check(len(inputs) == len(outputs) == len(reducer_order) == 1, "Unexpected number of actual backward tile calls")
    mx.eval(outputs[0], reducer_order[0])
    return values, inputs[0], np.array(outputs[0], copy=True), np.asarray(reducer_order[0])


def timed_pairs(mx, shape, modified, fresh, case_index, target, camera, expected):
    factory = shape.backward_kernels
    warm, samples = [], []
    for sequence in range(-WARM, PAIRS):
        order = ROUTES if (sequence + case_index) % 2 == 0 else ROUTES[::-1]
        row = {}
        for route in order:
            session = fresh()
            before = memory(mx)
            mx.reset_peak_memory()
            scope = patch.object(shape, "backward_kernels", new=lambda: modified) if route == "candidate" else nullcontext()
            with scope:
                start = perf_counter_ns()
                outputs = session.step(target, camera)
                cost.materialize(mx, session, outputs)
                elapsed = perf_counter_ns() - start
            after = memory(mx)
            check(shape.backward_kernels is factory and elapsed > 0, "Tile timing altered the original factory or clock")
            exact = session.last_edit is None and cost.step_signature(outputs, session) == expected
            row[route] = dict(elapsed_ns=elapsed, allocator_before=before, allocator_after=after, exact=exact)
            del outputs, session
        destination = warm if sequence < 0 else samples
        destination.append(dict(pair=len(destination) + 1, order=list(order), observations=row))
    by_route = {route: [row["observations"][route]["elapsed_ns"] for row in samples] for route in ROUTES}
    ratios = [b/a for a, b in zip(by_route["baseline"], by_route["candidate"], strict=True)]
    exact = all(all(r["exact"] for r in row["observations"].values()) for row in warm + samples)
    return dict(warm_pairs=warm, measured_pairs=samples, exact=exact, paired_ratios=ratios,
                median_paired_ratio=median(ratios), p90_paired_ratio=quantiles(ratios, n=10, method="inclusive")[-1],
                route_time={route: profile.distribution(runs) for route, runs in by_route.items()},
                cost_gate=exact and median(ratios) <= RATIO_LIMIT)


def execute(mx, job, directory):
    from mlx_gs.prepared_train import POLICY
    from mlx_gs.prepared_train_streamed import open_prepared
    from mlx_gs.training import deterministic_shape as shape, deterministic_shape_keyfix as keyfix, practical_checkpoint as codec
    from mlx_gs.training.deterministic_shape_directional import DirectionalShapeSession
    from mlx_gs.training.practical_session import PopulationPolicy
    from phase291_320.phase387_loss_candidate import make_loss

    check(job in jobs(STAGE), "Unexpected native Kitchen subgroup-liveness experiment")
    source, store, spec, identity, frozen, expected, old_checkpoints, attribution = inputs()
    directory = Path(directory) / "kitchen-liveness.private"
    directory.mkdir(mode=0o700)
    original_factory = shape.backward_kernels
    baseline = original_factory()
    modified = candidate.candidate_kernels(baseline)
    boundary = synthetic(mx, baseline, modified)
    prepared = []
    with open_prepared(source, job["descriptor_sha256"], store) as (actual, arrays):
        check(actual == spec and {key: cost.array_signature(arrays[key]) for key in cost.FIELDS} ==
              expected["initial_parameter_signatures"], "Frozen Kitchen post-profile preparation differs")
        params = {key: mx.array(arrays[key]) for key in cost.FIELDS}
        for name, slot in zip(cost.CASES, frozen["slots"], strict=True):
            frame = arrays["targets"][slot]
            check(cost.array_signature(frame)["sha256"] == expected["target_sha256"][name], "Frozen Kitchen target differs")
            width, height = spec["size"]
            fx, fy, cx, cy = map(float, arrays["intrinsics"][slot])
            camera = SimpleNamespace(W=width, H=height, W2C=mx.array(arrays["W2C"][slot]), fx=fx, fy=fy, cx=cx, cy=cy)
            target = mx.array(frame.astype(np.float32) / np.float32(255))
            mx.eval(params, target, camera.W2C)
            prepared.append((target, camera))

    def fresh_case(index):
        if index == 0:
            session = DirectionalShapeSession(params, identity, PopulationPolicy(**POLICY), spec["sampler_order"], spec["seed"])
        else:
            session = DirectionalShapeSession.load(old_checkpoints["active"], identity)
        check(session.steps == index and not session.edits and session.next_view() == frozen["slots"][index],
              "Kitchen state does not expose its frozen camera next")
        cost.materialize(mx, session)
        return session

    rows = []
    with patch.object(keyfix, "loss_for", make_loss()):
        for index, ((target, camera), witness) in enumerate(zip(prepared, expected["cases"], strict=True)):
            case = witness["case"]
            signatures, kernel_inputs, paths, plans, raw, flag = {}, {}, {}, {}, {}, None
            for route, kernels in zip(ROUTES, (baseline, modified), strict=True):
                session = fresh_case(index)
                outputs, supplied, partials, order = observe(mx, shape, kernels, session, target, camera)
                signatures[route] = cost.step_signature(outputs, session)
                kernel_inputs[route] = {name: cost.array_signature(value)
                                        for name, value in zip(candidate.TILE_INPUTS, supplied, strict=True)}
                model = directory / f"{case}-{route}.splat"
                session.save(model)
                raw_path = directory / f"{case}-{route}-partials.npy"
                with raw_path.open("xb") as stream:
                    np.save(stream, partials, allow_pickle=False)
                plan_path = directory / f"{case}-{route}-plan.npz"
                m, q, o, _, ids, offsets, _, _, _, spec_arg = supplied
                plan = dict(ids=np.asarray(ids), offsets=np.asarray(offsets), order=order)
                with plan_path.open("xb") as stream:
                    np.savez(stream, **plan)
                paths[route] = (model, raw_path, plan_path)
                raw[route] = partials
                plans[route] = plan
                if route == "baseline":
                    flags_path = directory / f"{case}-liveness.npy"
                    flag = candidate.liveness(mx, m, q, o, ids, offsets, spec_arg, out=flags_path)
                    flag["artifact_sha256"] = digest(flags_path)
                memory(mx)
                del session, outputs, supplied, partials
            base_path = paths["baseline"][0]
            trial_path = paths["candidate"][0]
            expected_signature = witness["output_signatures"]
            control = cost.compare_checkpoints(codec, {"baseline": old_checkpoints[case], "fork": base_path},
                                               identity, expected_signature)
            check(signatures["baseline"] == expected_signature and control == witness["checkpoint_sha256"],
                  "Actual baseline did not reproduce its frozen Kitchen state")
            step_match = signatures["candidate"] == expected_signature
            inputs_exact = kernel_inputs["baseline"] == kernel_inputs["candidate"]
            plans_exact = all(plans["baseline"][key].tobytes() == plans["candidate"][key].tobytes()
                              for key in plans["baseline"]) and np.array_equal(
                                  plans["baseline"]["order"], np.argsort(plans["baseline"]["ids"], kind="stable"))
            partials_exact = exact_raw(raw["baseline"], raw["candidate"])
            header_a, arrays_a = codec.load(base_path, identity)
            header_b, arrays_b = codec.load(trial_path, identity)
            checkpoint_exact = (len(arrays_a) == len(arrays_b) == 19 and header_a == header_b and
                                all(arrays_a[key].tobytes() == arrays_b[key].tobytes() for key in arrays_a) and
                                base_path.read_bytes() == trial_path.read_bytes())
            rows.append(dict(case=case, camera=witness["camera"], liveness=flag, partials_exact=partials_exact,
                             partials_shape=list(raw["baseline"].shape),
                             partials_sha256={route: digest(paths[route][1]) for route in ROUTES},
                             packed_plan_exact=plans_exact, plan_sha256={route: digest(paths[route][2]) for route in ROUTES},
                             tile_inputs_exact=inputs_exact, tile_inputs=kernel_inputs,
                             exact_step=step_match, signatures=signatures, exact_checkpoint=checkpoint_exact,
                             checkpoint_sha256={route: digest(paths[route][0]) for route in ROUTES},
                             exact=inputs_exact and plans_exact and partials_exact and step_match and checkpoint_exact, timing=None))
            del raw, plans
        exact_gate = boundary["exact"] and boundary["positive_negative_partial"] and all(row["exact"] for row in rows)
        opportunity_gate = all(row["liveness"]["opportunity_gate"] for row in rows)
        if exact_gate and opportunity_gate:
            for index, ((target, camera), witness) in enumerate(zip(prepared, expected["cases"], strict=True)):
                rows[index]["timing"] = timed_pairs(mx, shape, modified, lambda: fresh_case(index), index,
                                                     target, camera, witness["output_signatures"])
    check(shape.backward_kernels is original_factory, "Phase 401 did not restore the original kernel factory")
    if exact_gate:
        exact_gate = all(row["timing"] is None or row["timing"]["exact"] for row in rows)
    cost_gate = exact_gate and opportunity_gate and all(row["timing"]["cost_gate"] for row in rows)
    disposition = ("NUMERICAL_FAIL" if not exact_gate else "DEFERRED_LOW_OPPORTUNITY" if not opportunity_gate else
                   "PASS" if cost_gate else "COST_FAIL")
    return dict(scene="kitchen", disposition=disposition, exact_gate=exact_gate, opportunity_gate=opportunity_gate,
                cost_gate=cost_gate, cases=rows, synthetic=boundary, attribution=attribution,
                ratio_limit=RATIO_LIMIT, prepared_target_reads=2, source_image_reads=0, dev_reads=0, final_reads=0)


def worker(args):
    fd = require_inherited_lease()
    job = json.loads(args.worker)
    check(job in jobs(STAGE), "Unexpected Phase 401 worker")
    wheels = json.loads((args.out.parent / "wheel_cache_manifest.json").read_bytes())
    check(wheels == json.loads((HERE / WHEELS).read_bytes()) and not wheels["missing"], "Native dependencies differ")
    import mlx.core as mx

    mx.set_cache_limit(6 * 2**30)
    try:
        before = resource(mx)
        with mx.stream(mx.gpu):
            result = execute(mx, job, args.out.parent)
        result["worker_resources"] = [before, resource(mx)]
        check(require_inherited_lease() == fd, "Kitchen subgroup-liveness worker lost its lease")
    finally:
        sleep(4)
    checksum = sha256(json.dumps(result, sort_keys=True, allow_nan=False).encode()).hexdigest()
    write_report(args.out, dict(status="PASS", job=job, invariants=invariants(), runtime=metadata(),
                               dependency_inventory_sha=hash_inventory(inventory()), result=result,
                               output_checksums={"result": checksum}))
    return 0


def main():
    cli = parser()
    cli.add_argument("--cpu-preflight", action="store_true")
    args = cli.parse_args()
    if args.worker:
        return worker(args)
    matrix = jobs(STAGE)
    if args.cpu_preflight:
        write_report(args.out, dict(status="PASS", phase=STAGE, jobs=matrix, candidate=candidate.cpu_preflight(),
                                   source_sha256={name: digest(HERE / name) for name in SOURCES}, image_reads=0))
        return 0
    check(args.resume_from is None and args.stop_after is None, "Expected a fresh Kitchen liveness experiment")
    rc, cpu, _ = command(["sysctl", "-n", "machdep.cpu.brand_string"], timeout=10)
    check(rc == 0 and cpu.strip() == "Apple M4", "Verified Apple M4 host required")

    def summarize(rows, stage):
        check(stage == STAGE, "Phase 401 worker stage differs")
        result, = indexed(rows, matrix).values()
        return result["result"]

    with (patch.object(admission, "CEILING", GPU_CEILING),
          patch.object(training_lease, "stable_gate", shared_admission)):
        return campaign(args, STAGE, Path(__file__).name, lambda stage: matrix, summarize, SOURCES)


if __name__ == "__main__":
    sys.exit(main())
