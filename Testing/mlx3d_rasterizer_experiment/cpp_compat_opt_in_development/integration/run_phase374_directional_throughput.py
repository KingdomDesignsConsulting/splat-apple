"""Measure paired, synchronized optional directional steps on the Phase 369 fixture."""
from hashlib import sha256
import json
import os
from pathlib import Path
from statistics import median
import sys
from time import perf_counter_ns, sleep
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import phase191_training_lease as training_lease
import run_phase181_matched_capacity as admission
from phase138_checkpoint import hash_inventory
from phase140_gpu_lease import require_inherited_lease
from phase147_evidence import indexed
from qualification_common import HERE, ROOT, digest, invariants, inventory, metadata, write_report
from run_phase164_dense import memory, parser
from run_phase231_foundation import campaign
from run_phase297_replay import check, resource
from run_phase334_kitchen_final import GPU_CEILING, shared_admission
from run_phase369_directional_restart import FIXTURE, FIXTURE_SHA, inputs as fixture_inputs

STAGE = "374"
CONTRACT = "phase291_320/PHASE374_DIRECTIONAL_THROUGHPUT_CONTRACT.md"
PREFLIGHT = "phase291_320/phase374_cpu_preflight.json"
CASES = ("ordinary", "active")
SLOT = {"ordinary": 1, "active": 0}
FIELDS = ("means", "scales", "quaternions", "opacities", "sh_coeffs")
ROUTES = ("v3", "v4")
WARM_PAIRS = 2
SAMPLES = 7
P369_REPORT_SHA = "728a046c328921d4ebcc1eab718d43cc094ee74fe1127700f7aafcd836c612e8"


def accepted_prior():
    name = os.environ.get("PHASE374_P369_REPORT")
    check(name, "Authenticated Phase 369 native restart is required")
    path = Path(name).resolve(strict=True)
    check(digest(path) == P369_REPORT_SHA, "Phase 369 native report does not match its trusted digest")
    doc = json.loads(path.read_bytes())
    check(doc["phase"] == "369" and doc["status"] == "PASS" and
          doc["executed_verified"] == len(doc["workers"]) == 5 and doc["reused"] == 0 and
          doc["peak_admitted_pct"] <= 15, "Phase 369 native worker qualification is incomplete")
    dirname = path.with_name(path.stem+"_artifacts")
    archived_manifest = json.loads((dirname / "manifest.json").read_bytes())
    check(archived_manifest == doc["manifest"], "Phase 369 archived manifest differs")
    for row in doc["workers"]:
        checkpoint = row["checkpoint"]
        stored = dirname / (row["name"]+".json")
        check(digest(stored) == checkpoint["report_sha"] and json.loads(stored.read_bytes()) == row["result"] and
              digest(dirname / (row["name"]+".log")) == checkpoint["log_sha"] and checkpoint["returncode"] == 0,
              "Phase 369 guarded worker binding differs")
    matrix = doc["matrix"]
    activation = matrix["active_update"]["active_evidence"]
    check(matrix["source_fixture_report_sha256"] == FIXTURE_SHA and matrix["fresh_cli_processes"] == 4 and
          matrix["exact_recovery"] and matrix["endpoint_fields"] == 19 and matrix["scheduled_edit"] == 120 and
          activation["selected_rows"] == [713] and activation["selected_interactions"] == 1 and
          activation["forward_and_loss_exact"] and activation["ordinary_native_selected_rows"] == 0 and
          activation["ordinary_gradients_forward_and_loss_exact"] and
          matrix["source_image_reads"] == matrix["dev_reads"] == matrix["final_reads"] == 0,
          "Phase 369 fixture activation and exact recovery are required")
    return P369_REPORT_SHA, activation["directional_tile_visits"]


def jobs(stage):
    check(stage == STAGE and GPU_CEILING == 15, "Unexpected paired timing admission or stage")
    _, _, spec, frozen = fixture_inputs()
    prior, visits = accepted_prior()
    return [
        dict(stage=stage, kind="real", workload="paired-directional", density="4096x640x480", block=block,
             mode=case, seed=spec["seed"], gpu_ceiling=GPU_CEILING, prior_sha256=prior,
             descriptor_sha256=frozen["descriptor_sha256"], prepared_sha256=frozen["prepared_sha256"],
             camera=spec["views"][SLOT[case]]["id"], expected_tile_visits=visits if case=="active" else 0)
        for block, case in enumerate(CASES)
    ]


def array_sha(value):
    return sha256(np.asarray(value).tobytes()).hexdigest()


def bind_inputs(mx, case):
    from mlx_gs.prepared_train_streamed import open_prepared

    descriptor, storage, spec, frozen = fixture_inputs()
    slot = SLOT[case]
    with open_prepared(descriptor, frozen["descriptor_sha256"], storage) as (checked, arrays):
        check(checked == spec, "Authenticated descriptor contents differ")
        source = frozen["source_proof"]
        observed_parameters = {name: array_sha(arrays[name]) for name in FIELDS}
        check(observed_parameters == source["initial_parameter_sha256"] and
              {name: array_sha(arrays[name]) for name in ("W2C", "intrinsics")} == frozen["initial_camera_array_sha256"],
              "Authenticated initial calls differ")
        pixels = arrays["targets"][slot]
        target_sha = array_sha(pixels)
        check(target_sha == source["ordered_source"][slot]["prepared_input_rgb_sha256"], "Prepared target bytes differ")
        target = mx.array(pixels.astype(np.float32)/np.float32(255))
        params = {name: mx.array(arrays[name]) for name in FIELDS}
        width, height = spec["size"]
        fx, fy, cx, cy = map(float, arrays["intrinsics"][slot])
        camera = SimpleNamespace(W=width, H=height, W2C=mx.array(arrays["W2C"][slot]), fx=fx, fy=fy, cx=cx, cy=cy)
    mx.eval(params, target, camera.W2C)
    return spec, frozen, params, target, camera, target_sha


def identities(spec, descriptor_sha):
    from mlx_gs.training import directional_identity, keyfix_identity

    legacy = dict(spec, version=3, backend=keyfix_identity.BACKEND)
    legacy_bytes = (json.dumps(legacy, sort_keys=True, separators=(",", ":"))+"\n").encode("utf-8")
    return dict(v3=keyfix_identity.checkpoint_identity(sha256(legacy_bytes).hexdigest()),
                v4=directional_identity.checkpoint_identity(descriptor_sha))


def snapshot(loss, image, grads, session):
    # Keep CPU evidence without retaining the previous route's native buffers.
    return dict(loss=np.array(loss, copy=True), image=np.array(image, copy=True),
                gradients={field: np.array(grads[field], copy=True) for field in FIELDS},
                parameters={field: np.array(session.params[field], copy=True) for field in FIELDS})


def validate_pair(baseline, directional, selected):
    check(all(np.isfinite(baseline[name]).all() and baseline[name].tobytes() == directional[name].tobytes()
              for name in ("loss", "image")),
          "Loss or forward frame differs across the two qualified routes")
    for key in ("gradients", "parameters"):
        for field in FIELDS:
            a, b = baseline[key][field], directional[key][field]
            check(a.shape == b.shape and a.dtype == b.dtype and np.isfinite(a).all() and np.isfinite(b).all(),
                  "Nonfinite or differently shaped native output")
            if field == "means":
                a, b = a[~selected], b[~selected]
            check(a.tobytes() == b.tobytes(), "Native update changed properties outside directional mean rows")


def signatures(outcome):
    return {key: {field: array_sha(value) for field, value in record.items()}
            if isinstance(record, dict) else array_sha(record) for key, record in outcome.items()}


def verify_branch(fresh, update, case, expected_visits):
    from mlx_gs.training import directional_mean

    old_gate, old_pullback = directional_mean.eligibility, directional_mean.pullback
    old_worklist = directional_mean._selected_worklist
    masks, direct, visits = [], [], []

    def gate(*args, **kwargs):
        result = old_gate(*args, **kwargs)
        masks.append(result)
        return result

    def pullback(*args, **kwargs):
        result = old_pullback(*args, **kwargs)
        direct.append(result)
        return result

    def worklist(*args, **kwargs):
        result = old_worklist(*args, **kwargs)
        visits.append((len(result[0]), int(result[3])))
        return result

    baseline = snapshot(*update(fresh("v3")))
    with (patch.object(directional_mean, "eligibility", gate),
          patch.object(directional_mean, "pullback", pullback),
          patch.object(directional_mean, "_selected_worklist", worklist)):
        candidate = snapshot(*update(fresh("v4")))
    check(len(masks) == 1, "Native optional branch did not evaluate one eligibility mask")
    selected = np.asarray(masks[0])
    expected_rows = [713] if case == "active" else []
    check(selected.dtype == np.bool_ and selected.shape == (4096,) and
          np.flatnonzero(selected).tolist() == expected_rows,
          "Fresh timing case changed native conditioned selection")
    validate_pair(baseline, candidate, selected)
    if expected_rows:
        check(len(direct) == 1 and visits == [(1, expected_visits)] and expected_visits > 0 and
              np.array_equal(np.asarray(direct[0][0]), selected) and
              np.asarray(direct[0][1])[selected].tobytes()==candidate["gradients"]["means"][selected].tobytes(),
              "Active directional worklist or gradient application differs")
    else:
        check(not visits and not direct, "Ordinary camera built a directional worklist")
    proof = dict(selected_rows=expected_rows, directional_interactions=sum(n for n, _ in visits),
                 directional_tile_visits=sum(n for _, n in visits), exact_ordinary_fields=True,
                 selected_gradient_bytes_differ=(
                     baseline["gradients"]["means"][selected].tobytes() != candidate["gradients"]["means"][selected].tobytes()
                 ))
    return selected, {key: signatures(value) for key, value in (("v3", baseline), ("v4", candidate))}, proof


def diagnostic(mx, job):
    from mlx_gs.prepared_train import POLICY
    from mlx_gs.training.deterministic_shape_directional import DirectionalShapeSession
    from mlx_gs.training.deterministic_shape_keyfix import KeyfixShapeSession
    from mlx_gs.training.practical_session import PopulationPolicy

    case = job["mode"]
    spec, frozen, params, target, camera, target_sha = bind_inputs(mx, case)
    run_identity = identities(spec, frozen["descriptor_sha256"])
    sessions = {"v3": KeyfixShapeSession, "v4": DirectionalShapeSession}
    policy = PopulationPolicy(**POLICY)

    def fresh(route):
        session = sessions[route](dict(params), run_identity[route], policy, spec["sampler_order"], spec["seed"])
        check(session.steps == 0 and session.edits == 0 and all(
            name not in optimizer.state for name, optimizer in session.optimizers.items()),
            "Paired timing did not start from a fresh optimizer")
        mx.eval(session.params)
        return session

    def update(session):
        loss, image, gradients = session.step(target, camera)
        mx.eval(loss, image, gradients, session.params, [optimizer.state for optimizer in session.optimizers.values()])
        return loss, image, gradients, session

    selected, qualification, branch = verify_branch(fresh, update, case, job["expected_tile_visits"])
    samples = []
    for sequence in range(-WARM_PAIRS, SAMPLES):
        order = ROUTES if sequence % 2 == 0 else ROUTES[::-1]
        records, actual = {}, {}
        for route in order:
            session = fresh(route)
            before = memory(mx)
            mx.reset_peak_memory()
            start = perf_counter_ns()
            result = update(session)
            elapsed_ns = perf_counter_ns()-start
            after = memory(mx)
            check(elapsed_ns > 0 and session.steps == 1 and session.last_edit is None,
                  "Timing step was invalid or crossed an edit boundary")
            actual[route] = snapshot(*result)
            del result, session
            check(signatures(actual[route]) == qualification[route], "Fresh-step route bytes changed across repetitions")
            records[route] = dict(update_ns=elapsed_ns, allocator_before=before, allocator_after=after)
        validate_pair(actual["v3"], actual["v4"], selected)
        if sequence >= 0:
            samples.append(dict(pair=sequence+1, order=list(order), observations=records))
    check({name: array_sha(params[name]) for name in FIELDS} == frozen["source_proof"]["initial_parameter_sha256"],
          "Measured steps mutated the shared fresh parameters")
    ratios = [row["observations"]["v4"]["update_ns"]/row["observations"]["v3"]["update_ns"] for row in samples]
    return dict(scope="single synchronized fresh-state training update", camera=job["camera"], target_sha256=target_sha,
                selected_update=branch, native_signatures=qualification, raw_pairs=samples, warm_pairs=WARM_PAIRS,
                median_update_ms={route: median(r["observations"][route]["update_ns"] for r in samples)/1e6
                                  for route in ROUTES},
                paired_v4_to_v3_ratios=ratios, median_paired_ratio=median(ratios), paired_ratio_range=[min(ratios), max(ratios)],
                earlier_elapsed_context=1.05, prepared_training_frame_reads=1,
                raw_source_image_reads=0, dev_reads=0, final_reads=0, published_models=0)


def worker(args):
    require_inherited_lease()
    job = json.loads(args.worker)
    check(job in jobs(STAGE), "Unexpected paired directional job")
    expected = json.loads((HERE / "phase291_320/wheels.json").read_bytes())
    actual = json.loads((args.out.parent / "wheel_cache_manifest.json").read_bytes())
    check(actual == expected and not actual["missing"], "Unexpected paired timing dependencies")
    import mlx.core as mx

    mx.set_cache_limit(6 * 2**30)
    before = resource(mx)
    try:
        with mx.stream(mx.gpu):
            result = diagnostic(mx, job)
        result["resources"] = [before, resource(mx)]
    finally:
        sleep(4)
    write_report(args.out, dict(status="PASS", job=job, invariants=invariants(), runtime=metadata(),
                                dependency_inventory_sha=hash_inventory(inventory()), result=result,
                                output_checksums={"training_target": result["target_sha256"],
                                                  "qualified_frame": result["native_signatures"]["v4"]["image"]}))
    return 0


def summarize(rows, stage):
    reports = [item["result"] for item in indexed(rows, jobs(stage)).values()]
    return dict(rows=reports, measured_pairs_per_camera=SAMPLES, route_repeatability=True,
                prior_limit_context=1.05, dev_reads=0, final_reads=0)


def main():
    sys.path.insert(0, str(ROOT))
    cli = parser()
    cli.add_argument("--cpu-preflight", action="store_true")
    args = cli.parse_args()
    if args.worker:
        return worker(args)
    check(args.resume_from is None and args.stop_after is None, "Paired probe requires both fresh camera workers")
    if args.cpu_preflight:
        check(not args.out.exists(), "CPU preflight output exists")
        write_report(args.out, dict(status="PASS", jobs=jobs(STAGE), image_reads=0))
        return 0
    check(digest(HERE / PREFLIGHT) == "872614eb83908b7a7e8ff9a280d00178bd095e537cf0ba56f47f1aa6c72f9cb3",
          "Frozen Phase 374 CPU preflight differs")
    sources = (CONTRACT, PREFLIGHT, FIXTURE, "run_phase369_directional_restart.py", "run_phase334_kitchen_final.py",
               "phase291_320/wheels.json", "run_phase297_replay.py",
               "../../../../mlx_gs/prepared_train.py", "../../../../mlx_gs/prepared_train_streamed.py",
               "../../../../mlx_gs/training/deterministic_shape_keyfix.py",
               "../../../../mlx_gs/training/deterministic_shape_directional.py",
               "../../../../mlx_gs/training/directional_mean.py", "../../../../mlx_gs/training/directional_identity.py",
               "../../../../mlx_gs/training/practical_session.py", "../../../../mlx_gs/training/adaptive_session.py",
               "../../../../mlx_gs/training/deterministic_shape.py", "../../../../mlx_gs/training/bounded_tiles_keyfix.py",
               "../../../../mlx_gs/training/separable_loss.py")
    with patch.object(admission, "CEILING", GPU_CEILING), patch.object(training_lease, "stable_gate", shared_admission):
        return campaign(args, STAGE, Path(__file__).name, jobs, summarize, sources)


if __name__ == "__main__":
    sys.exit(main())
