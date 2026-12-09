"""Exercise live/restored recovery across one scheduled Bonsai population edit."""
import hashlib
from importlib.util import module_from_spec, spec_from_file_location
import json
import os
from pathlib import Path
from statistics import median, quantiles
import sys
from time import perf_counter, sleep
from unittest.mock import patch

from phase138_checkpoint import hash_inventory
from phase140_gpu_lease import require_inherited_lease
from phase147_evidence import indexed
from qualification_common import HERE, ROOT, digest, invariants, inventory, metadata, write_report
from run_phase164_dense import memory, parser
from run_phase192_training import digest_arrays
from run_phase231_foundation import campaign
from run_phase256_practical import exact_state, state as checkpoint_state
from run_phase261_integrated import SOURCES
from run_phase295_control import PIN, PROTOCOL
from run_phase297_replay import check, difference, resource, state
from run_phase317_318_frozen import BASE, DOC, PREFIX, RECEIPTS, camera, jobs as frozen_jobs, load_target

STAGE = "323"
FIRST_STEP, EDIT_STEP, LAST_STEP = 601, 720, 725
WARMUP_STEPS = 5
REFERENCE = "phase291_320/PHASE323_POPULATION_RESUME_CONTRACT.md"
CANDIDATE = "../../../../mlx_gs/training/deterministic_shape.py"
CANDIDATE_SHA = "0ceb8f9c25150b72c201eaa57bddc5960389433509c4f47c256bec7d6b9cbbba"


def jobs(stage):
    check(stage == STAGE and digest(HERE / CANDIDATE) == CANDIDATE_SHA, "Phase or candidate identity differs")
    return [
        dict(job, stage=stage, mode="population-resume", first_step=FIRST_STEP,
             edit_step=EDIT_STEP, last_step=LAST_STEP,
             arm_order=["candidate", "control"] if job["block"] % 2 == 0 else ["control", "candidate"])
        for job in frozen_jobs("318")
    ]


def fixture(np, job, codec):
    base = PREFIX / f'real_bonsai_4096x256x192_{job["block"]}_dynamic-frozen'
    checkpoint = base.with_suffix(".private.splat")
    endpoint = base.with_suffix(".endpoint.json")
    hashes = job["hashes"]
    check(digest(checkpoint) == hashes["checkpoint"] and digest(endpoint) == hashes["endpoint"],
          "Original Phase 295 state or endpoint differs")
    identity = json.loads(endpoint.read_text())["identity"]
    header, tensors = codec.load(checkpoint, identity)
    runtime = header["runtime"]
    order = runtime["sampler_order"]
    check(header["steps"] == FIRST_STEP - 1 and len(order) == 255 and order == list(range(len(order))),
          "Unexpected Phase 295 training itinerary")
    check(runtime["seed"] == job["seed"] and runtime["policy"]["interval"] == 120
          and runtime["policy"]["growth"] == 128 and runtime["policy"]["max_points"] == 6144
          and (FIRST_STEP - 1) // 120 + 1 == EDIT_STEP // 120 == LAST_STEP // 120,
          "Unexpected single scheduled population edit")
    parameters = [tensors["parameter_" + field] for field in codec.FIELDS]
    moments = [tensors[moment + "_" + field] for field in codec.FIELDS for moment in ("m", "v")]
    counters = [np.array(header["steps"], dtype=np.uint64)] * len(codec.FIELDS)
    stats = [tensors[key] for key in ("ids", "parents", "score", "observations")]
    check(digest_arrays(np, parameters + moments + counters + stats) == hashes["step600"],
          "Original state digest differs")

    bundle = BASE / "prepared-inputs" / f'p295-center-{job["seed"]}'
    receipt = bundle / "receipt.json"
    check(digest(receipt) == RECEIPTS[job["block"]], "Original input receipt differs")
    spec = json.loads(receipt.read_text())
    arrays = bundle / "initial_state.npz"
    check(digest(arrays) == spec["initial_state_sha256"], "Original prepared cameras differ")
    views = json.loads(PROTOCOL.read_text())["views"]
    records = sorted((row for row in views if row["role"] in ("train", "dev")),
                     key=lambda row: (row["role"] != "train", row["name"]))
    check(len(records) == 270 and spec["camera_order"] == [row["name"] for row in records],
          "Unexpected training or development view order")
    check(all(row["role"] == "train" for row in records[:255])
          and all(row["role"] == "dev" for row in records[255:]), "Unexpected view roles")
    with np.load(arrays, allow_pickle=False) as prepared:
        matrices = prepared["W2C"]
        intrinsics = prepared["intrinsics"]
    check(matrices.shape == (270, 4, 4) and matrices.dtype == np.float32
          and intrinsics.shape == (270, 4) and intrinsics.dtype == np.float64
          and np.isfinite(matrices).all() and np.isfinite(intrinsics).all(), "Invalid prepared cameras")

    frames = [
        (step, order[(step - 1) % len(order)], records[order[(step - 1) % len(order)]])
        for step in range(FIRST_STEP, LAST_STEP + 1)
    ]
    check(len({index for _, index, _ in frames}) == len(frames), "Repeated training cameras in bounded fixture")
    return checkpoint, identity, frames, records[255:], matrices, intrinsics


def cpu_preflight():
    import numpy as np

    spec = spec_from_file_location("phase323_codec", ROOT / "mlx_gs/training/practical_checkpoint.py")
    codec = module_from_spec(spec)
    spec.loader.exec_module(codec)
    root = Path(os.environ["BONSAI_IMAGES_2"])
    outcomes = []
    for job in jobs(STAGE):
        _, _, frames, dev, _, _ = fixture(np, job, codec)
        for row in [*(frame[2] for frame in frames), *dev]:
            check(digest(root / row["name"]) == row["sha256"], "Original train/dev image differs")
        outcomes.append(dict(seed=job["seed"], checkpoint_sha256=job["hashes"]["checkpoint"],
                             training_views=len(frames), development_views=len(dev),
                             edit_view=frames[EDIT_STEP - FIRST_STEP][2]["name"]))
    return dict(status="PASS", scope="CPU fixture identity only", fixtures=outcomes)


def initialize_inputs(mx, np, frames, dev, matrices, intrinsics):
    train = [(step, index, row["name"], camera(mx, matrices[index], intrinsics[index]),
              load_target(mx, np, row)) for step, index, row in frames]
    development = [(row["name"], camera(mx, matrices[255 + i], intrinsics[255 + i]),
                    load_target(mx, np, row)) for i, row in enumerate(dev)]
    mx.eval([target for *_, target in train + development])
    return train, development


def training_step(mx, np, session, frame):
    step, index, name, cam, target = frame
    check(session.steps == step - 1 and session.next_view() == index, "Training sampler differs")
    tick = perf_counter()
    loss, rgb, gradients = session.step(target, cam)
    mx.eval(loss, rgb, gradients)
    elapsed = perf_counter() - tick
    check(session.steps == step and np.isfinite(loss.item()), "Invalid completed training step")
    return dict(step=step, view=name, loss=float(loss.item()), seconds=elapsed,
                population=len(session.ids), memory=memory(mx)), rgb


def observed_step(mx, np, session, frame):
    """Record the actual ordered stable IDs entering apply_edit and verify its remap."""
    original = session.apply_edit
    events = []

    def record(clone, split, prune, *, validate=None):
        requested = [np.asarray(rows).astype(np.int64) for rows in (clone, split, prune)]
        old_ids, old_parents, next_id = session.ids.copy(), session.parents.copy(), session.next_id
        moments = {
            name: {key: np.asarray(value).copy() for key, value in optimizer.state[name].items()}
            for name, optimizer in session.optimizers.items()
        }
        outcome = original(clone, split, prune, validate=validate)
        clone_rows, split_rows, prune_rows = requested
        children = np.concatenate((clone_rows, np.repeat(split_rows, 2)))
        keep = np.delete(np.arange(len(old_ids)), np.concatenate((split_rows, prune_rows)))
        child_ids = np.arange(next_id, next_id + len(children), dtype=np.int64)
        expect_ids = np.concatenate((old_ids[keep], child_ids))
        expect_parents = np.concatenate((old_parents[keep], old_ids[children]))
        lineage_exact = np.array_equal(session.ids, expect_ids) and np.array_equal(session.parents, expect_parents)
        remap_checks = {
            name: all(
                np.array_equal(np.asarray(session.optimizers[name].state[name][key])[:len(keep)], before[keep])
                and not np.asarray(session.optimizers[name].state[name][key])[len(keep):].any()
                for key, before in old.items()
            )
            for name, old in moments.items()
        }
        events.append(dict(
            outcome=outcome, clone=old_ids[clone_rows].tolist(), split=old_ids[split_rows].tolist(),
            prune=old_ids[prune_rows].tolist(), children=child_ids.tolist(), parents=old_ids[children].tolist(),
            lineage_exact=bool(lineage_exact), moments_exact=remap_checks,
            next_id_exact=bool(session.next_id == next_id + len(children)),
            reset_exact=bool(not np.asarray(session.score).any() and not np.asarray(session.observations).any()),
        ))
        return outcome

    with patch.object(session, "apply_edit", record):
        measurement, image = training_step(mx, np, session, frame)
    return measurement, image, events


def compare(np, live, restored):
    discrete = (
        live.steps == restored.steps and live.edits == restored.edits and live.next_id == restored.next_id
        and live.sampler_order == restored.sampler_order and live.policy == restored.policy
        and live.rng.bit_generator.state == restored.rng.bit_generator.state
        and np.array_equal(live.ids, restored.ids) and np.array_equal(live.parents, restored.parents)
        and np.array_equal(np.asarray(live.observations), np.asarray(restored.observations))
    )
    aligned = np.array_equal(live.ids, restored.ids)
    deltas = {}
    if aligned:
        left, right = state(live), state(restored)
        deltas = {key: difference(np, left[key], right[key]) for key in left}
    return dict(discrete_exact=bool(discrete), aligned=bool(aligned), deltas=deltas,
                close=bool(discrete and not any(row["violations"] for row in deltas.values())))


def development_score(mx, np, session, views):
    from mlx_gs.training.bounded_tiles import render
    from mlx_gs.training.losses import ssim

    scores = []
    for name, cam, target in views:
        image = render(session.params, cam)
        mse = mx.mean(mx.square(image - target))
        similarity = ssim(image[None], target[None])
        mx.eval(mse, similarity)
        psnr = float(-10 * np.log10(max(float(mse.item()), 1e-10)))
        score = float(similarity.item())
        check(np.isfinite([psnr, score]).all(), "Nonfinite development score")
        scores.append(dict(view=name, psnr=psnr, ssim=score))
        memory(mx)
    return dict(psnr=float(np.mean([row["psnr"] for row in scores])),
                ssim=float(np.mean([row["ssim"] for row in scores])), views=scores)


def compare_arm(mx, np, session, train, dev, out, mode):
    before_edit, after = train[:EDIT_STEP - FIRST_STEP], train[EDIT_STEP - FIRST_STEP:]
    resources = [dict(after_step=session.steps, **resource(mx))]
    timings = []
    for frame in before_edit:
        row, _ = training_step(mx, np, session, frame)
        timings.append(row)
        if row["step"] % 10 == 0:
            resources.append(dict(after_step=row["step"], **resource(mx)))
    checkpoint = out.with_suffix(f".{mode}.step{EDIT_STEP - 1}.private.splat")
    session.save(checkpoint)
    restored = type(session).load(checkpoint, session.identity)
    exact_state(mx, np, session, restored)
    resources.append(dict(after_step=session.steps, **resource(mx)))
    pairs = []
    for frame in after:
        left, live_rgb, live_events = observed_step(mx, np, session, frame)
        right, restored_rgb, restored_events = observed_step(mx, np, restored, frame)
        pairs.append(dict(
            step=frame[0], live=left, restored=right, events_live=live_events, events_restored=restored_events,
            rgb_exact=np.asarray(live_rgb).tobytes() == np.asarray(restored_rgb).tobytes(),
            comparison=compare(np, session, restored),
            live_ids_sha256=digest_arrays(np, (session.ids, session.parents)),
            restored_ids_sha256=digest_arrays(np, (restored.ids, restored.parents)),
        ))
        resources.append(dict(after_step=frame[0], **resource(mx)))
    evaluation = development_score(mx, np, session, dev)
    resources.append(dict(after_step=session.steps, checkpoint="development", **resource(mx)))
    final_checkpoint = out.with_suffix(f".{mode}.step{LAST_STEP}.private.splat")
    session.save(final_checkpoint)
    sustained = [row["seconds"] for row in timings[WARMUP_STEPS:]]
    events = pairs[0]["events_live"]
    scheduled = len(events) == 1 and events[0]["outcome"] is not None
    topology = scheduled and all(
        event["lineage_exact"] and event["next_id_exact"] and event["reset_exact"]
        and all(event["moments_exact"].values())
        for row in pairs[:1] for branch in ("events_live", "events_restored") for event in row[branch]
    )
    passed = bool(
        topology and pairs[0]["rgb_exact"] and pairs[0]["events_live"] == pairs[0]["events_restored"]
        and all(not row["events_live"] and not row["events_restored"] for row in pairs[1:])
        and all(row["comparison"]["close"] for row in pairs)
    )
    return dict(contract_pass=passed, scheduled_edit=scheduled, edit_integrity=topology,
                initial_restore_exact=True, prefix=timings, continuation=pairs, development=evaluation,
                resources=resources, sustained_steps=len(sustained), median_seconds=median(sustained),
                p95_seconds=quantiles(sustained, n=20, method="inclusive")[-1],
                checkpoint_before_sha256=digest(checkpoint), checkpoint_after_sha256=digest(final_checkpoint))


def run_case(mx, np, job, out):
    from mlx_gs.training import practical_checkpoint as codec
    from mlx_gs.training.deterministic_shape import DeterministicShapeSession
    from mlx_gs.training.practical_session import PracticalSession

    resources = [resource(mx)]
    path, identity, frames, dev, matrices, intrinsics = fixture(np, job, codec)
    train, development = initialize_inputs(mx, np, frames, dev, matrices, intrinsics)
    resources.append(resource(mx))
    kinds = dict(control=PracticalSession, candidate=DeterministicShapeSession)
    results = {}
    for arm in job["arm_order"]:
        session = kinds[arm].load(path, identity)
        check(digest_arrays(np, checkpoint_state(session)) == job["hashes"]["step600"],
              "Loaded initial tensor state differs")
        mx.reset_peak_memory()
        results[arm] = compare_arm(mx, np, session, train, development, out, arm)
        del session
        mx.clear_cache()
    return dict(arms=results, protocol=PIN, resources=resources,
                timing_ratio=results["candidate"]["median_seconds"] / results["control"]["median_seconds"])


def worker(args):
    require_inherited_lease()
    job = json.loads(args.worker)
    check(job in jobs(STAGE), "Unexpected worker")
    check(json.loads((args.out.parent / "wheel_cache_manifest.json").read_text()) ==
          json.loads((DOC / "wheels.json").read_text()), "Isolated wheels differ")
    sys.path.insert(0, str(ROOT))
    import mlx.core as mx
    import numpy as np

    mx.set_cache_limit(6 * 2**30)
    try:
        result = run_case(mx, np, job, args.out)
    finally:
        sleep(4)
    payload = json.dumps(result, sort_keys=True, allow_nan=False).encode()
    checksums = dict(metrics=hashlib.sha256(payload).hexdigest())
    for arm, result_arm in result["arms"].items():
        checksums[f"{arm}_before"] = result_arm["checkpoint_before_sha256"]
        checksums[f"{arm}_after"] = result_arm["checkpoint_after_sha256"]
    write_report(args.out, dict(status="PASS", job=job, invariants=invariants(), runtime=metadata(),
                                dependency_inventory_sha=hash_inventory(inventory()), result=result,
                                output_checksums=checksums))


def summarize(rows, stage):
    results = indexed(rows, jobs(stage)).values()
    by_seed = []
    for record in results:
        result = record["result"]
        arms = result["arms"]
        by_seed.append(dict(seed=record["job"]["seed"], candidate=arms["candidate"]["contract_pass"],
                            control=arms["control"]["contract_pass"], timing_ratio=result["timing_ratio"],
                            psnr_delta=arms["candidate"]["development"]["psnr"] -
                            arms["control"]["development"]["psnr"]))
    return dict(candidates_pass=all(row["candidate"] for row in by_seed),
                controls_pass=all(row["control"] for row in by_seed), seeds=by_seed)


if __name__ == "__main__":
    cli = parser()
    cli.add_argument("--cpu-preflight", action="store_true")
    args = cli.parse_args()
    if args.worker:
        sys.exit(worker(args))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.cpu_preflight:
        write_report(args.out, cpu_preflight())
        sys.exit(0)
    sys.exit(campaign(args, STAGE, Path(__file__).name, jobs, summarize, (
        *SOURCES, REFERENCE, CANDIDATE, "run_phase295_control.py", "run_phase297_replay.py",
        "run_phase317_318_frozen.py", "phase295_prepare_sh0.py", "phase291_320/bonsai_protocol.json",
        "phase291_320/control_pins.json", "phase291_320/wheels.json",
        "phase291_320/phase295_review/physical_audit.json", "phase291_320/PHASE317_318_CONTRACT.md",
    )))
