"""Qualify the opt-in full-population shape derivative on preserved recovery fixtures."""
import hashlib
from importlib.util import module_from_spec, spec_from_file_location
import json
import os
from pathlib import Path
from statistics import median
import sys
from tempfile import TemporaryDirectory
from time import perf_counter, sleep

from phase138_checkpoint import hash_inventory
from phase140_gpu_lease import require_inherited_lease
from phase147_evidence import indexed
from qualification_common import HERE, ROOT, digest, invariants, inventory, metadata, write_report
from run_phase164_dense import memory, parser
from run_phase192_training import digest_arrays
from run_phase231_foundation import campaign, frame_identity, selected
from run_phase256_practical import exact_state, state as checkpoint_state
from run_phase261_integrated import SOURCES
from run_phase295_control import PIN, PROTOCOL, verify_sources
from run_phase297_replay import CASES, EVIDENCE, check, difference, inputs, resource, state
from run_phase317_318_frozen import PREFIX, camera, geometry, jobs as frozen_jobs, load_target

DOC = HERE / "phase291_320"
STAGE = "321"
PAIRS = 4
CONTRACT = "phase291_320/PHASE321_INTEGRATED_RECOVERY.md"
PUBLIC_BASELINE = next(job for job in frozen_jobs("318") if job["seed"] == 20404)
CASES_AND_STEPS = (("287", 1), ("296", 1), ("318", 5))


def jobs(stage):
    verify_sources()
    check(stage == STAGE and digest(PROTOCOL) == PIN, "Unexpected experiment or protocol")
    return [
        dict(stage=stage, kind="contract", workload="gradient-reference", density="multicase",
             block=0, mode="signed-arbitrary-upstream", seed=32101, gpu_ceiling=35),
        *(
            dict(stage=stage, kind="real", workload="bonsai", density="4096x256x192",
                 block=block, mode=case, seed=20403 if case == "287" else 20404,
                 gpu_ceiling=35, steps=steps, pairs=PAIRS,
                 checkpoint_sha256=CASES[case][1] if case in CASES
                 else PUBLIC_BASELINE["hashes"]["checkpoint"])
            for block, (case, steps) in enumerate(CASES_AND_STEPS, 1)
        ),
    ]


def recovery_fixture(mx, np, job):
    case = job["mode"]
    if case in CASES:
        base, _, identity, row, stable_id, parent, field, view = CASES[case]
        path = (EVIDENCE / base).with_suffix(".private.splat")
        check(digest(path) == job["checkpoint_sha256"], "Original failing checkpoint differs")
        target, cam, name = inputs(mx, np, case)
        return path, identity, [(view, name, cam, target)], (row, stable_id, parent, field)

    check(case == "318", "Unexpected mode")
    base = PREFIX / f'real_bonsai_4096x256x192_{PUBLIC_BASELINE["block"]}_dynamic-frozen'
    path, endpoint = base.with_suffix(".private.splat"), base.with_suffix(".endpoint.json")
    check(digest(path) == job["checkpoint_sha256"] and
          digest(endpoint) == PUBLIC_BASELINE["hashes"]["endpoint"], "Selected baseline differs")
    identity = json.loads(endpoint.read_text())["identity"]
    frames = [
        (index, row["name"], camera(mx, transform, intrinsics), load_target(mx, np, row))
        for index, (row, transform, intrinsics) in enumerate(geometry(np, PUBLIC_BASELINE), 90)
    ]
    return path, identity, frames, None


def cpu_preflight():
    """Read only training inputs and authenticate checkpoint payloads without MLX."""
    import numpy as np

    spec = spec_from_file_location("phase321_ck", ROOT / "mlx_gs/training/practical_checkpoint.py")
    codec = module_from_spec(spec)
    spec.loader.exec_module(codec)
    views = json.loads(PROTOCOL.read_text())["views"]
    train = sorted((row for row in views if row["role"] == "train"), key=lambda row: row["name"])
    final_names = {row["name"] for row in views if row["role"] == "final"}
    image_root = Path(os.environ["BONSAI_IMAGES_2"])
    preflight = []
    for job in jobs(STAGE)[1:]:
        case = job["mode"]
        if case in CASES:
            base, _, ident, row, stable_id, parent, _, view = CASES[case]
            path = (EVIDENCE / base).with_suffix(".private.splat")
            header, arrays = codec.load(path, ident)
            check((int(arrays["ids"][row]), int(arrays["parents"][row])) == (stable_id,parent),
                  "Checkpoint lineage differs")
            if case == "287":
                files = selected("bonsai", 20)[-1]
                check(not final_names.intersection(f.name for f in files), "Legacy fixture touches final split")
                asset_sha = frame_identity("bonsai", 20)[0]
                check(asset_sha == "dbfacb792fa6653d83c6ea8dfa4a59602e9d678bc07bf4852bd85dd9f097d815",
                      "Legacy fixture differs")
                camera_names = [files[view].name]
            else:
                selected_view = train[view]
                check(digest(image_root / selected_view["name"]) == selected_view["sha256"],
                      "Original Phase 296 image differs")
                camera_names = [selected_view["name"]]
        else:
            base = PREFIX / f'real_bonsai_4096x256x192_{PUBLIC_BASELINE["block"]}_dynamic-frozen'
            path, endpoint = base.with_suffix(".private.splat"), base.with_suffix(".endpoint.json")
            check(digest(endpoint) == PUBLIC_BASELINE["hashes"]["endpoint"], "Baseline endpoint differs")
            header, arrays = codec.load(path, json.loads(endpoint.read_text())["identity"])
            params = [arrays["parameter_" + key] for key in codec.FIELDS]
            moments = [arrays[moment + "_" + key] for key in codec.FIELDS for moment in ("m","v")]
            steps = [np.array(600, dtype=np.uint64)] * len(codec.FIELDS)
            stats = [arrays[key] for key in ("ids", "parents", "score", "observations")]
            check(digest_arrays(np, params + moments + steps + stats) == PUBLIC_BASELINE["hashes"]["step600"],
                  "Selected checkpoint tensor digest differs")
            camera_names = []
            for row, _, _ in geometry(np, PUBLIC_BASELINE):
                check(row["role"] == "train" and digest(image_root / row["name"]) == row["sha256"],
                      "Selected continuation camera or target differs")
                camera_names.append(row["name"])
            view = 90
        runtime = header["runtime"]
        order = runtime["sampler_order"]
        check(digest(path) == job["checkpoint_sha256"] and header["steps"] == 600 and
              order[600 % len(order)] == view, "Original checkpoint bytes, step or sampler differ")
        preflight.append(dict(mode=case, checkpoint_sha256=job["checkpoint_sha256"],
                              verified_tensors=len(arrays), rows=header["population"],
                              first_camera_index=view, camera_names=camera_names))
    return dict(status="PASS", scope="CPU fixture authentication only", fixtures=preflight)


def runtime_pair(mx, np, live, other, frames, first_step, *, save_after_first=None):
    exact_state(mx, np, live, other)
    samples = []
    population = len(live.ids)
    exact_rgb_offsets = (0, 1) if save_after_first is not None else (0,)
    for offset, (index, name, cam, target) in enumerate(frames):
        step = first_step + offset
        check(live.next_view() == other.next_view() == index, "Recovery sampler differs")
        before = resource(mx)
        outcomes = []
        durations = []
        for session in (live, other):
            begin = perf_counter()
            loss, rgb, gradients = session.step(target, cam)
            mx.eval(loss, rgb, gradients)
            durations.append(perf_counter() - begin)
            outcomes.append((float(loss.item()), np.asarray(rgb), gradients))
        check(live.steps == other.steps == step and len(live.ids) == len(other.ids) == population and
              all(np.isfinite(loss) and np.isfinite(rgb).all() for loss, rgb, _ in outcomes),
              "Invalid step, loss, or RGB")
        left, right = state(live), state(other)
        check(left.keys() == right.keys(), "Incompatible continuation state")
        deltas = {key: difference(np, left[key], right[key]) for key in left}
        gradient_differences = {key: difference(np, outcomes[0][2][key], outcomes[1][2][key])
                                for key in outcomes[0][2]}
        rgb_exact = outcomes[0][1].tobytes() == outcomes[1][1].tobytes()
        samples.append(dict(
            step=step, view=name, rgb_exact=rgb_exact,
            loss=[o[0] for o in outcomes], seconds=durations,
            state_differences=deltas, gradient_differences=gradient_differences,
            state_pass=(offset not in exact_rgb_offsets or rgb_exact) and
                       not any(x["violations"] for x in deltas.values()),
            before=before, memory=memory(mx),
        ))
        if offset == 0 and save_after_first is not None:
            live.save(save_after_first)
            other = type(live).load(save_after_first, live.identity)
            exact_state(mx, np, live, other)
    return samples


def depth_and_tile_metrics(mx, params, frames):
    from mlx_gs.training.bounded_tiles import tile_plan
    from mlx_gs.training.differentiable import project

    metrics = []
    for _, name, cam, _ in frames:
        means, _, radii, visible, depths, _ = project(params, cam)
        ids, _ = tile_plan(means, radii, visible, depths, cam.H, cam.W)
        metrics.append(dict(view=name, population=len(means), interactions=len(ids)))
    return metrics


def real_recovery(mx, np, job):
    from mlx_gs.training.bounded_tiles import render as baseline_render
    from mlx_gs.training.deterministic_shape import DeterministicShapeSession, render as candidate_render
    from mlx_gs.training.practical_session import PracticalSession

    path, identity, frames, lineage = recovery_fixture(mx, np, job)
    check(len(frames) == job["steps"], "Unexpected fixture length")
    resources = [resource(mx)]
    initial = PracticalSession.load(path, identity)
    check(initial.steps == 600, "Original step differs")
    if lineage:
        row, stable_id, parent, _ = lineage
        check((int(initial.ids[row]), int(initial.parents[row])) == (stable_id, parent),
              "Original failure lineage differs")
    else:
        check(digest_arrays(np, checkpoint_state(initial)) == PUBLIC_BASELINE["hashes"]["step600"],
              "Selected baseline state differs")
    initial_forward = []
    for _, name, cam, _ in frames:
        reference = baseline_render(initial.params, cam)
        candidate = candidate_render(initial.params, cam)
        same_bits = np.asarray(reference).tobytes() == np.asarray(candidate).tobytes()
        initial_forward.append(dict(view=name, bitwise=same_bits))
    counts = depth_and_tile_metrics(mx, initial.params, frames)
    results = {}
    classes = (PracticalSession, DeterministicShapeSession)
    if job["block"] % 2 == 0:
        classes = classes[::-1]
    for session_cls in classes:
        mode = "baseline" if session_cls is PracticalSession else "candidate"
        pairs = []
        for _ in range(job["pairs"]):
            first, second = (session_cls.load(path, identity) for _ in range(2))
            exact_state(mx, np, initial, first)
            pairs.append(runtime_pair(mx, np, first, second, frames, 601))
            resources.append(resource(mx))
        results[mode] = dict(pairs=pairs, first_step_median_seconds=median(
            time for pair in pairs[1:] for time in pair[0]["seconds"]))
    with TemporaryDirectory(prefix="splat-phase321-live-") as tmp:
        path_after_first = Path(tmp) / "candidate.private.splat"
        first, second = (DeterministicShapeSession.load(path, identity) for _ in range(2))
        live_restored = runtime_pair(mx, np, first, second, frames, 601,
                                     save_after_first=path_after_first) if len(frames) > 1 else None
    resources.append(resource(mx))
    # Gradient differences are retained as diagnostics in addition to the
    # unchanged exact-next-RGB and parameter/moment continuation requirements.
    return dict(
        arms=results, interactions=counts, live_restored=live_restored, initial_forward=initial_forward,
        candidate_state_pass=all(row["bitwise"] for row in initial_forward)
        and all(row["state_pass"] for pair in results["candidate"]["pairs"] for row in pair)
        and (live_restored is None or all(row["state_pass"] for row in live_restored)),
        baseline_state_pass=all(row["state_pass"] for pair in results["baseline"]["pairs"] for row in pair),
        timing_ratio=results["candidate"]["first_step_median_seconds"] /
        results["baseline"]["first_step_median_seconds"], resources=resources,
    )


def worker(args):
    require_inherited_lease()
    job = json.loads(args.worker)
    check(job in jobs(STAGE), "Unexpected experiment job")
    check(json.loads((args.out.parent / "wheel_cache_manifest.json").read_text()) ==
          json.loads((DOC / "wheels.json").read_text()), "Isolated wheels differ")
    sys.path.insert(0, str(ROOT))
    import mlx.core as mx
    import numpy as np

    mx.set_cache_limit(6 * 2**30)
    try:
        if job["kind"] == "contract":
            from mlx_gs.training.deterministic_shape import render
            from phase291_320.audit_phase321_population_reference import contract

            start = resource(mx)
            result = dict(contract=contract(mx, np, render),
                          resources=[start, resource(mx)])
        else:
            result = real_recovery(mx, np, job)
    finally:
        sleep(4)
    payload = json.dumps(result, sort_keys=True, allow_nan=False).encode()
    write_report(args.out, dict(status="PASS", job=job, invariants=invariants(), runtime=metadata(),
                                dependency_inventory_sha=hash_inventory(inventory()), result=result,
                                output_checksums=dict(metrics=hashlib.sha256(payload).hexdigest())))


def summarize(rows, stage):
    results = indexed(rows, jobs(stage)).values()
    records = [r for r in results if r["job"]["kind"] == "real"]
    contracts = [r["result"]["contract"]["contract_pass"] for r in results if r["job"]["kind"] == "contract"]
    return dict(signed_vjp_pass=contracts == [True],
                recovery=[dict(mode=r["job"]["mode"], candidate=r["result"]["candidate_state_pass"],
                               baseline=r["result"]["baseline_state_pass"],
                               timing_ratio=r["result"]["timing_ratio"]) for r in records],
                recovery_pass=all(r["result"]["candidate_state_pass"] for r in records),
                qualified=contracts == [True] and all(r["result"]["candidate_state_pass"] for r in records))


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
        *SOURCES, CONTRACT, "run_phase295_control.py", "run_phase297_replay.py",
        "run_phase317_318_frozen.py", "phase295_prepare_sh0.py",
        "phase291_320/bonsai_protocol.json", "phase291_320/control_pins.json",
        "phase291_320/wheels.json", "phase291_320/phase295_review/physical_audit.json",
        "phase291_320/PHASE317_318_CONTRACT.md",
        "phase291_320/audit_phase321_population_reference.py",
        "../../../../mlx_gs/training/deterministic_shape.py",
    )))
