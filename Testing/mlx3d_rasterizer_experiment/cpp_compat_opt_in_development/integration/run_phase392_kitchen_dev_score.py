"""Score authenticated Kitchen development targets outside the paired training clock."""
from hashlib import sha256
import json
import math
import os
from pathlib import Path
from statistics import mean, median
import sys
from tempfile import TemporaryDirectory
from time import sleep
from unittest.mock import patch

import numpy as np

import phase191_training_lease as training_lease
import run_phase181_matched_capacity as admission
import run_phase376_directional_full_budget as kitchen
from phase138_checkpoint import hash_inventory
from phase140_gpu_lease import require_inherited_lease
from phase147_evidence import indexed
from qualification_common import HERE, ROOT, command, digest, invariants, inventory, metadata, write_report
from run_phase164_dense import memory, parser
from run_phase231_foundation import campaign
from run_phase297_replay import check, resource
from run_phase334_kitchen_final import GPU_CEILING, shared_admission

sys.path.insert(0, str(ROOT))
from mlx_gs import prepared_train, preview_checkpoint as preview
from mlx_gs.prepared_train_streamed import read_geometry
from mlx_gs.training import practical_checkpoint as codec

STAGE = "392"
REPORT_LIMIT = 64 * 2**20
ARCHIVE_LIMIT = 2 * 2**20
STEPS = tuple(range(0, 601, 60))
ROUTES = ("v4", "loss-three")
ORDERS = (ROUTES, ROUTES[::-1], ROUTES)
VIEW_IDS = tuple(f"dev-{i:04d}" for i in range(12))
PSNR_GAIN = 3.0103
COST_LIMIT = 0.98
PAIR_SPREAD_LIMIT = 1.10
ARM_SPREAD_LIMIT = 1.15
SOURCES = (
    "phase291_320/PHASE392_KITCHEN_TIME_TO_QUALITY_CONTRACT.md",
    "phase291_320/wheels.json", "prepare_phase392_kitchen_dev_quality.py",
    "preflight_phase392_kitchen_dev_quality.py", "run_phase376_directional_full_budget.py",
    "run_phase334_kitchen_final.py", "run_phase181_matched_capacity.py", "run_phase297_replay.py",
    "run_phase164_dense.py",
    "../../../../mlx_gs/preview_checkpoint.py", "../../../../mlx_gs/prepared_train_streamed.py",
    "../../../../mlx_gs/prepared_train.py", "../../../../mlx_gs/training/practical_checkpoint.py",
    "../../../../mlx_gs/training/losses.py", "../../../../mlx_gs/training/bounded_tiles_keyfix.py",
    "../../../../mlx_gs/training/differentiable.py", "../../../../mlx_gs/renderer/projected_metal.py",
)


def read_json(path, expected, limit):
    raw = preview.read_verified(path, expected, limit)
    return json.loads(raw, object_pairs_hook=preview.unique_object)


def local_inputs():
    from prepare_phase392_kitchen_dev_quality import inputs

    descriptor, store, spec = kitchen.inputs()
    bundle = Path(os.environ["PHASE392_KITCHEN_COMPANION"]).resolve(strict=True)
    bundle_sha = os.environ["PHASE392_KITCHEN_COMPANION_SHA256"]
    receipt, manifest = inputs(bundle, bundle_sha)
    check(receipt["descriptor_sha256"] == kitchen.V4 and receipt["prepared_sha256"] == kitchen.STORE and
          receipt["protocol_sha256"] == spec["protocol_sha256"] and manifest["phase"] == 392 and
          manifest["scene"] == "Kitchen" and manifest["version"] == 1 and
          manifest["size"] == spec["size"] == [640, 480] and
          tuple(row["id"] for row in manifest["views"]) == VIEW_IDS and
          all(row["role"] == "dev" and row["size"] == [640, 480] for row in manifest["views"]),
          "Kitchen development roles or prepared training identity differ")
    for row in manifest["views"]:
        preview_descriptor(spec, row, kitchen.V4)
    return descriptor, store, spec, bundle, bundle_sha, receipt, manifest


def training_archives(geometry_sha):
    path = Path(os.environ["PHASE392_TRAIN_REPORT"]).resolve(strict=True)
    report_sha = os.environ["PHASE392_TRAIN_REPORT_SHA256"]
    report = read_json(path, report_sha, REPORT_LIMIT)
    directory = path.with_name(path.stem + "_artifacts")
    manifest = report["manifest"]
    check(report["phase"] == manifest["phase"] == STAGE and report["status"] == "PASS" and
          report["executed_verified"] == len(report["workers"]) == len(manifest["jobs"]) == 6 and
          report["reused"] == 0 and report["matrix"]["exact_gate"] and
          json.loads((directory / "manifest.json").read_bytes(), object_pairs_hook=preview.unique_object) == manifest,
          "A fresh exact six-worker training report is required before development scoring")
    for name, expected in manifest["scripts"].items():
        source = (HERE / name).resolve(strict=True)
        check(source.is_relative_to(ROOT) and digest(source) == expected, "Archived training source differs")
    identity = kitchen.checkpoint_identity(kitchen.V4)
    expected_order = [(pair, position, route) for pair, order in enumerate(ORDERS, 1)
                      for position, route in enumerate(order)]
    archives = []
    with patch.object(admission, "CEILING", GPU_CEILING):
        for entry, job, expected in zip(report["workers"], manifest["jobs"], expected_order, strict=True):
            name = entry["name"]
            check(Path(name).name == name and (job["pair"], job["position"], job["route"]) == expected and
                  job["stage"] == STAGE and job["workload"] == "kitchen-training-archive" and
                  job["descriptor_sha256"] == kitchen.V4 and
                  job["prepared_sha256"] == kitchen.STORE, "Training worker order or identity differs")
            check(admission.verify(directory, name, job, manifest) == (entry["checkpoint"], entry["result"]) and
                  Path(entry["checkpoint"]["original"]).resolve(strict=True) == directory.resolve(strict=True),
                  "Guarded training worker receipt differs")
            result = entry["result"]["result"]
            relative = result["archive_directory"]
            check(relative == f"{name}.archive", "Invalid training archive directory")
            folder = directory / relative
            check(folder.is_dir() and not folder.is_symlink(), "Missing private training archive")
            archive = read_json(folder / "archive.json", result["archive_sha256"], ARCHIVE_LIMIT)
            check(report["matrix"]["workers"][job["block"]] == result and result["exact_retained_phase376"] is True and
                  archive["phase"] == 392 and archive["scene"] == "kitchen" and
                  archive["route"] == job["route"] and archive["identity"] == identity and
                  archive["descriptor_sha256"] == kitchen.V4 and archive["prepared_sha256"] == kitchen.STORE and
                  archive["geometry_sha256"] == geometry_sha and archive["training_reads"] == STEPS[-1] and
                  archive["development_reads"] == archive["final_reads"] ==
                  result["development_reads"] == result["final_reads"] == 0 and
                  all(archive[key] == result[key] for key in
                      ("rows", "training_seconds", "filter_setup_ns", "archive_capture_excluded_seconds")) and
                  math.isfinite(result["wall_seconds"]) and
                  archive["training_seconds"] + archive["archive_capture_excluded_seconds"] <= result["wall_seconds"] and
                  tuple(row["step"] for row in archive["rows"]) == STEPS,
                  "Training archive identities or checkpoint grid differ")
            archives.append(dict(pair=job["pair"], route=job["route"], path=folder, archive=archive,
                                 archive_sha256=result["archive_sha256"], worker_sha256=entry["checkpoint"]["report_sha"],
                                 worker_wall_seconds=result["wall_seconds"]))
    return report_sha, archives


def observations(archives, initial):
    shared = {}
    checkpoints, arms = {}, []
    initial_parameter_digests = {key: sha256(initial[key].tobytes()).hexdigest() for key in codec.FIELDS}
    initial_state = None
    for entry in archives:
        rows = entry["archive"]["rows"]
        previous = 0.
        lane = []
        for row in rows:
            step = row["step"]
            observed = row["observed_seconds"]
            state = row["state_sha256"]
            check(type(observed) in (float, int) and math.isfinite(observed) and observed > previous and
                  isinstance(state, str) and preview.SHA256.fullmatch(state), "Invalid synchronized observation")
            previous = observed
            if step == 0:
                check(row["checkpoint"] is row["checkpoint_sha256"] is None and
                      row["parameter_sha256"] == initial_parameter_digests and
                      (initial_state is None or state == initial_state), "Shared initial parameter state differs")
                initial_state = state
                score_id = state
            else:
                expected = f"checkpoints/step-{step:04d}.splat"
                parent = entry["path"] / "checkpoints"
                score_id = row["checkpoint_sha256"]
                check(row["checkpoint"] == expected and parent.is_dir() and not parent.is_symlink(),
                      "Unexpected training checkpoint path")
                checkpoint = entry["path"] / expected
                preview.read_verified(checkpoint, score_id, preview.CHECKPOINT_LIMIT)
                record = (score_id, state)
                check(shared.setdefault(step, record) == record, "Exact checkpoints or states diverged")
                location = checkpoints.setdefault(score_id, (checkpoint, step))
                check(location[1] == step, "Checkpoint digest has inconsistent step identities")
            lane.append(dict(step=step, observed_seconds=observed, score_id=score_id))
        elapsed = entry["archive"]["training_seconds"]
        check(type(elapsed) in (float, int) and math.isfinite(elapsed) and lane[-1]["observed_seconds"] <= elapsed,
              "Final observation exceeds the authenticated training clock")
        arms.append(dict(pair=entry["pair"], route=entry["route"], observations=lane,
                         training_seconds=elapsed, filter_setup_ns=entry["archive"]["filter_setup_ns"],
                         worker_wall_seconds=entry["worker_wall_seconds"], archive_sha256=entry["archive_sha256"],
                         worker_sha256=entry["worker_sha256"]))
    check(initial_state not in checkpoints and len(checkpoints) == len(STEPS) - 1,
          "Unexpected authenticated checkpoint count")
    return checkpoints, arms, initial_state


def bind():
    _, store, spec, bundle, bundle_sha, receipt, manifest = local_inputs()
    store_manifest = read_json(store / "manifest.json", kitchen.STORE, ARCHIVE_LIMIT)
    geometry_sha = store_manifest["geometry_sha256"]
    report_sha, archives = training_archives(geometry_sha)
    geometry = preview.read_verified(store / "geometry.npz", geometry_sha, prepared_train.BUNDLE_LIMIT)
    arrays = read_geometry(geometry, len(spec["views"]))
    initial = {key: arrays[key] for key in codec.FIELDS}
    checkpoints, arms, state = observations(archives, initial)
    job = dict(stage=STAGE, kind="real", workload="kitchen-dev-score", density="4096x640x480", block=0,
               mode="deduplicated-development", seed=spec["seed"], gpu_ceiling=GPU_CEILING,
               descriptor_sha256=kitchen.V4, prepared_sha256=kitchen.STORE,
               companion_receipt_sha256=bundle_sha, companion_manifest_sha256=receipt["development_manifest_sha256"],
               training_report_sha256=report_sha, initial_state_sha256=state,
               checkpoint_sha256=list(checkpoints), arms=arms)
    return job, spec, bundle, manifest, initial, checkpoints


def jobs(stage):
    check(stage == STAGE and GPU_CEILING == 15, "Unexpected development scoring stage or resource policy")
    return [bind()[0]]


def score_metrics(mx, frame, target):
    from mlx_gs.training.losses import ssim

    pixels = mx.array(frame)
    mse = mx.mean(mx.square(pixels - target))
    similarity = ssim(pixels[None], target[None])
    mx.eval(mse, similarity)
    error, score = mse.item(), similarity.item()
    check(math.isfinite(error) and error >= 0 and math.isfinite(score), "Nonfinite development metric")
    return dict(mse=error, psnr=-10 * math.log10(max(error, 1e-10)), ssim=score)


def preview_descriptor(spec, row, checkpoint_sha256):
    camera = {key: row[key] for key in ("id", "role", "size", "intrinsics", "w2c")}
    result = dict(version=2, renderer=preview.KEYFIX_RENDERER, checkpoint_sha256=checkpoint_sha256,
                  identity=kitchen.checkpoint_identity(kitchen.V4),
                  provenance={key: spec[key] for key in ("protocol_sha256", "prepared_sha256")}, camera=camera)
    preview.validate_descriptor(result)
    return result


def aggregate(per_view):
    check(tuple(row["view"] for row in per_view) == VIEW_IDS, "Missing or unordered per-view scores")
    for row in per_view:
        check(all(math.isfinite(row[key]) for key in ("mse", "psnr", "ssim")) and row["mse"] >= 0 and
              row["psnr"] == -10 * math.log10(max(row["mse"], 1e-10)), "Invalid per-view development score")
    return dict(psnr=mean(row["psnr"] for row in per_view), ssim=mean(row["ssim"] for row in per_view))


def quality_decision(arms, scores):
    want = [(pair, route) for pair, order in enumerate(ORDERS, 1) for route in order]
    check([(row["pair"], row["route"]) for row in arms] == want, "Unexpected paired scoring matrix")
    initial_digest = arms[0]["observations"][0]["score_id"]
    check(all(row["observations"][0]["step"] == 0 and row["observations"][0]["score_id"] == initial_digest
              for row in arms), "Initial score identity differs between arms")
    initial = scores[initial_digest]
    threshold = dict(psnr=initial["psnr"] + PSNR_GAIN, ssim=initial["ssim"])
    pairs = []
    for index in range(0, len(arms), 2):
        ordered = arms[index:index+2]
        observations_by_arm = {}
        for arm in ordered:
            observations_by_arm[arm["route"]] = [dict(**row, **scores[row["score_id"]]) for row in arm["observations"]]
        endpoints = {route: rows[-1]["observed_seconds"] for route, rows in observations_by_arm.items()}
        common_budget = min(endpoints.values())
        matched, crossings = {}, {}
        for route, rows in observations_by_arm.items():
            matched[route] = next((row for row in reversed(rows) if row["observed_seconds"] <= common_budget), None)
            crossings[route] = next((row for row in rows if row["psnr"] >= threshold["psnr"] and
                                      row["ssim"] >= threshold["ssim"]), None)
        ratio = (crossings["loss-three"]["observed_seconds"] / crossings["v4"]["observed_seconds"]
                 if all(crossings.values()) else None)
        pairs.append(dict(pair=ordered[0]["pair"], order=[row["route"] for row in ordered],
                          crossings=crossings, first_crossing_ratio=ratio, endpoint_seconds=endpoints,
                          total_training_seconds={row["route"]: row["training_seconds"] for row in ordered},
                          worker_wall_seconds={row["route"]: row["worker_wall_seconds"] for row in ordered},
                          filter_setup_ns={row["route"]: row["filter_setup_ns"] for row in ordered},
                          right_censored_at={route: observations_by_arm[route][-1] for route in ROUTES
                                             if crossings[route] is None}, common_budget_seconds=common_budget,
                          common_budget_observations=matched,
                          common_budget_delta=({key: matched["loss-three"][key] - matched["v4"][key]
                                                for key in ("psnr", "ssim")} if all(matched.values()) else None)))

    ratios = [row["first_crossing_ratio"] for row in pairs]
    completed = all(value is not None for value in ratios)
    endpoint_spreads = {route: spread([row["endpoint_seconds"][route] for row in pairs]) for route in ROUTES}
    total_spreads = {route: spread([row["total_training_seconds"][route] for row in pairs]) for route in ROUTES}
    summary = dict(initial=initial, threshold=threshold, pairs=pairs, endpoint_time_spreads=endpoint_spreads,
                   total_training_time_spreads=total_spreads,
                   crossing_complete=completed, crossing_step=None, median_paired_ratio=None,
                   first_crossing_time_spreads=None, paired_ratio_spread=None,
                   cost_limit=COST_LIMIT, paired_ratio_spread_limit=PAIR_SPREAD_LIMIT,
                   arm_time_spread_limit=ARM_SPREAD_LIMIT)
    if any(row["common_budget_delta"] is None for row in pairs):
        return dict(**summary, disposition="INCOMPLETE", reason="common-budget-before-first-observation", speed_gate=None)
    if not completed:
        return dict(**summary, disposition="INCOMPLETE", reason="right-censored", speed_gate=None)

    steps = {row["crossings"][route]["step"] for row in pairs for route in ROUTES}
    if len(steps) != 1:
        return dict(**summary, disposition="FAIL", reason="different-crossing-steps", speed_gate=False)
    ratio_spread = spread(ratios)
    crossing_spreads = {route: spread([row["crossings"][route]["observed_seconds"] for row in pairs]) for route in ROUTES}
    paired_median = median(ratios)
    summary.update(crossing_step=steps.pop(), median_paired_ratio=paired_median,
                   first_crossing_time_spreads=crossing_spreads, paired_ratio_spread=ratio_spread)
    if ratio_spread > PAIR_SPREAD_LIMIT or max(*crossing_spreads.values(), *total_spreads.values()) > ARM_SPREAD_LIMIT:
        return dict(**summary, disposition="INCOMPLETE", reason="timing-spread", speed_gate=None)
    passed = paired_median <= COST_LIMIT
    return dict(**summary, disposition="PASS" if passed else "FAIL",
                reason="qualified-time-to-quality" if passed else "material-cost-gate", speed_gate=passed)


def spread(values):
    return max(values) / min(values)


def evaluate(mx, expected, directory):
    from prepare_phase392_kitchen_dev_quality import read_target

    job, spec, bundle, manifest, initial, checkpoints = bind()
    check(job == expected, "Expected development scoring inputs changed")
    before = resource(mx)
    evidence = directory / "development-scores.jsonl"
    score_rows = {}
    with evidence.open("x") as stream, TemporaryDirectory(prefix="splat-phase392-score-") as scratch:
        targets = {}
        for row in manifest["views"]:
            rgb = read_target(bundle, row)
            check(rgb.dtype == np.uint8 and rgb.shape == (480, 640, 3), "Unexpected prepared development RGB")
            targets[row["id"]] = mx.array(rgb.astype(np.float32) / np.float32(255))
        mx.eval(targets)
        for score_id in (job["initial_state_sha256"], *checkpoints):
            if score_id == job["initial_state_sha256"]:
                params, step = initial, 0
            else:
                checkpoint, step = checkpoints[score_id]
                copy = Path(scratch) / "verified.splat"
                copy.write_bytes(preview.read_verified(checkpoint, score_id, preview.CHECKPOINT_LIMIT))
                header, arrays = codec.load(copy, kitchen.checkpoint_identity(kitchen.V4))
                check(header["steps"] == step and header["runtime"]["seed"] == spec["seed"] and len(arrays) == 19 and
                      header["runtime"]["sampler_order"] == spec["sampler_order"],
                      "Scored checkpoint header or decoded field count differs")
                params = {key: arrays["parameter_" + key] for key in codec.FIELDS}
            per_view = []
            for row in manifest["views"]:
                frame, telemetry = preview.render_frame(preview_descriptor(spec, row, score_id), params)
                check(0 <= telemetry["interactions"] <= 2_000_000, "Development preview interaction bound exceeded")
                metrics = score_metrics(mx, frame, targets[row["id"]])
                per_view.append(dict(view=row["id"], frame_sha256=sha256(frame.tobytes()).hexdigest(),
                                     interactions=telemetry["interactions"], allocator=memory(mx), **metrics))
            score = dict(step=step, per_view=per_view, **aggregate(per_view), resource=resource(mx))
            score_rows[score_id] = score
            stream.write(json.dumps(dict(score_id=score_id, **score), sort_keys=True, allow_nan=False) + "\n")
            stream.flush()
            os.fsync(stream.fileno())

    means = {key: {metric: row[metric] for metric in ("psnr", "ssim")} for key, row in score_rows.items()}
    return dict(scores=score_rows, score_sha256=digest(evidence), unique_checkpoints=len(checkpoints),
                development_target_reads=len(VIEW_IDS), training_target_reads=0, final_image_reads=0,
                resources=[before, resource(mx)], quality=quality_decision(job["arms"], means))


def worker(args):
    fd = require_inherited_lease()
    job = json.loads(args.worker)
    check(job in jobs(STAGE), "Unexpected development scoring worker")
    wheels = json.loads((args.out.parent / "wheel_cache_manifest.json").read_bytes())
    check(wheels == json.loads((HERE / "phase291_320/wheels.json").read_bytes()) and not wheels["missing"],
          "Isolated development scoring dependencies differ")
    import mlx.core as mx

    limit = 6 * 2**30
    mx.set_cache_limit(limit)
    try:
        with mx.stream(mx.gpu):
            result = evaluate(mx, job, args.out.parent)
        check(mx.set_cache_limit(limit) == limit and require_inherited_lease() == fd,
              "Development scorer changed cache configuration or inherited lease")
        result["configured_cache_limit_bytes"] = limit
    finally:
        sleep(4)
    checksum = sha256(json.dumps(result, sort_keys=True, allow_nan=False).encode()).hexdigest()
    write_report(args.out, dict(status="PASS", job=job, invariants=invariants(), runtime=metadata(),
                               dependency_inventory_sha=hash_inventory(inventory()), result=result,
                               output_checksums={"result": checksum, "scores": result["score_sha256"]}))
    return 0


def summarize(rows, stage):
    item, = indexed(rows, jobs(stage)).values()
    return item["result"]


def main():
    cli = parser()
    cli.add_argument("--cpu-preflight", action="store_true")
    args = cli.parse_args()
    if args.worker:
        return worker(args)
    if args.cpu_preflight:
        write_report(args.out, dict(status="PASS", phase=STAGE, jobs=jobs(STAGE), development_target_reads=0))
        return 0
    check(args.attest_m4 and args.stop_after is None and args.resume_from is None,
          "Development scoring requires a fresh attested serial M4 worker")
    rc, cpu, _ = command(["sysctl", "-n", "machdep.cpu.brand_string"], timeout=10)
    check(rc == 0 and cpu.strip() == "Apple M4", "Verified Apple M4 host required")
    with (patch.object(admission, "CEILING", GPU_CEILING),
          patch.object(training_lease, "stable_gate", shared_admission)):
        return campaign(args, STAGE, Path(__file__).name, jobs, summarize, SOURCES)


if __name__ == "__main__":
    sys.exit(main())
