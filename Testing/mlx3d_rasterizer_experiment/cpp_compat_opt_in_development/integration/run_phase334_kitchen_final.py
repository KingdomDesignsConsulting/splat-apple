"""Score frozen Kitchen endpoint and archived matched-time pairs on the sealed cohort."""

from contextlib import contextmanager
from hashlib import sha256
import json
import math
import os
from pathlib import Path
from statistics import mean, median
import sys
from time import sleep
from unittest.mock import patch

import numpy as np

import phase191_training_lease as training_lease
import run_phase181_matched_capacity as admission
from phase138_checkpoint import hash_inventory
from phase140_gpu_lease import require_inherited_lease
from phase147_evidence import indexed
from phase295_prepare_sh0 import pose, raster_intrinsics
from qualification_common import HERE, ROOT, digest, invariants, inventory, metadata, write_report
from run_phase164_dense import memory, parser
from run_phase192_training import digest_arrays
from run_phase231_foundation import campaign
from run_phase256_practical import state
from run_phase261_integrated import SOURCES
from run_phase297_replay import check, resource
from run_phase317_318_frozen import camera, load_target
from run_phase331_kitchen_three_arm import SPLIT_SHA, cohort, inputset

STAGE = "334"
SEEDS = (20402, 20403, 20404)
ARMS = ("original-filename", "derivative-shuffle")
EVALUATIONS = ("endpoint", "matched-time")
REPLAY_ELAPSED_LIMIT = 1.05
GPU_CEILING = 15
DOC = HERE / "phase291_320"
RESULTS = ROOT / "results/phase291-320"
CONTRACT = "phase291_320/PHASE334_KITCHEN_FINAL_EVALUATION_CONTRACT.md"
P331 = DOC / "phase331_kitchen_three_arm_readback.json"
P331_SHA = "b87769f88928baa348bf01bb9468d56cbf007e64e02a5515a8ae959b534381fb"
MAP_SHA = "2faa1eac0b7afa11afbe827bc935bc43d35b32158142546fb5b93064c0d08311"


def hash_field(value):
    return isinstance(value, str) and len(value) == 64 and set(value) <= set("0123456789abcdef")


def selection():
    path = Path(os.environ["KITCHEN_PHASE334_SELECTION"])
    expected = os.environ["KITCHEN_PHASE334_SELECTION_SHA256"]
    check(digest(P331) == P331_SHA and digest(path) == expected, "Reviewed scoring selection differs")
    spec = json.loads(path.read_text())
    previous = json.loads(P331.read_text())
    check(spec["phase"] == 334 and spec["status"] == "FROZEN" and spec["final_reads"] == 0 and
          spec["phase328_manifest_sha256"] == SPLIT_SHA and spec["map_receipt_sha256"] == MAP_SHA and
          spec["phase331_report_sha256"] == previous["report_sha256"] and
          spec["phase331_inputset_sha256"] == previous["inputset_sha256"] and
          hash_field(spec["phase332_report_sha256"]) and previous["screen"]["nomination_pass"],
          "Selection disagrees with authorized Kitchen context")
    budgets = {str(row["seed"]): row["common_seconds"] for row in previous["screen"]["contrasts"]["combined"]}
    check(spec["budgets"] == budgets and set(budgets) == set(map(str, SEEDS)), "Measured budget changed")
    ratios = spec["replay_elapsed_ratios"]
    check(set(ratios) == set(budgets) and
          all(math.isfinite(v) and v > 0 for v in ratios.values()) and
          spec["replay_elapsed_limit"] == REPLAY_ELAPSED_LIMIT and
          spec["replay_elapsed_gate_pass"] is (median(ratios.values()) <= REPLAY_ELAPSED_LIMIT),
          "Archived replay elapsed-gate record differs")
    snapshots = spec["snapshots"]
    identities = {(s["seed"], s["mode"], s["evaluation"]) for s in snapshots}
    check(len(snapshots) == 12 and identities == {(seed, arm, eval) for seed in SEEDS
                                                 for arm in ARMS for eval in EVALUATIONS},
          "Incomplete scored model selection")
    for row in snapshots:
        exact = row["evaluation"] == "endpoint"
        check(all(hash_field(row[k]) for k in ("checkpoint_sha256", "state_sha256", "identity", "worker_sha256")) and
              row["source_phase"] == (331 if exact else 332) and
              math.isfinite(row["observed_seconds"]) and (
                  row["step"] == 600 and row["observed_seconds"] > 0 if exact else
                  row["step"] == 0 and row["observed_seconds"] == 0 or
                  row["step"] in range(60, 601, 60) and
                  0 < row["observed_seconds"] <= budgets[str(row["seed"])]
              ),
              "Scored checkpoint step or observation time differs")
    return spec, expected


def accepted_localization(spec, selection_sha):
    path = Path(os.environ["KITCHEN_PHASE333_FINAL_RECEIPT"])
    map_path = Path(os.environ["KITCHEN_PHASE329_MAP_RECEIPT"])
    expected = os.environ["KITCHEN_PHASE333_FINAL_RECEIPT_SHA256"]
    check(digest(path) == expected and digest(map_path) == MAP_SHA, "Reviewed final pose evidence differs")
    result, training = (json.loads(p.read_text()) for p in (path, map_path))
    check(result["phase"] == 333 and result["status"] == "PASS" and result["map_phase"] == 329 and
          result["phase328_manifest_sha256"] == SPLIT_SHA and result["map_receipt_sha256"] == MAP_SHA and
          result["scoring_selection_sha256"] == selection_sha and result["final_reads"] == 12 and
          result["phase331_report_sha256"] == spec["phase331_report_sha256"] and
          result["phase332_report_sha256"] == spec["phase332_report_sha256"] and
          result["dev_reads"] == 0 and result["calibration_refined"] is False and
          result["train_database_changed"] is False and not result["rejected"] and
          result["map_files_sha256"] == training["model_files_sha256"] and
          result["database_sha256"] == training["database_sha256"], "Final localization is unqualified")
    poses = result["poses"]
    names = cohort()["final"]
    check(sorted(poses) == names and all(poses[name]["name"] == name and poses[name]["role"] == "final"
          and poses[name]["model"] == "PINHOLE" and poses[name]["image_size"] == training["camera"]["size"]
          and poses[name]["intrinsics"] == training["camera"]["params"] and hash_field(poses[name]["sha256"])
          for name in names), "Unexpected sealed cohort or final calibration")
    return [poses[name] for name in names], expected


def reports(spec):
    by_phase = {}
    for phase in (331, 332):
        path = Path(os.environ[f"KITCHEN_PHASE{phase}_REPORT"])
        check(digest(path) == spec[f"phase{phase}_report_sha256"], "Frozen training receipt differs")
        raw = json.loads(path.read_text())
        check(raw["status"] == "PASS" and raw["phase"] == str(phase), "Source experiment did not complete")
        directory = path.with_name(path.stem + "_artifacts")
        manifest = raw["manifest"]
        check(manifest == json.loads((directory / "manifest.json").read_text()) and
              all(digest(HERE / rel) == expected for rel, expected in manifest["scripts"].items()),
              "Source experiment manifest differs")
        by_phase[phase] = (raw, directory)
    return by_phase


def checkpoint(row, source):
    phase, step = row["source_phase"], row["step"]
    raw, directory = source[phase]
    parents = [w for w in raw["workers"] if w["result"]["job"]["seed"] == row["seed"]
               and w["result"]["job"]["mode"] == row["mode"]]
    check(len(parents) == 1, "Expected one origin worker per checkpoint")
    parent = parents[0]
    report = directory / (parent["name"] + ".json")
    log = report.with_suffix(".log")
    mark = report.with_suffix(".checkpoint.json")
    worker = json.loads(report.read_text())
    marker = json.loads(mark.read_text())
    check(worker == parent["result"] and marker == parent["checkpoint"] and
          marker["manifest"] == raw["manifest"] and marker["job"] == worker["job"] and
          worker["status"] == "PASS" and marker["returncode"] == 0 and
          marker["report_sha"] == digest(report) == row["worker_sha256"] and marker["log_sha"] == digest(log),
          "Source worker receipt changed")
    result = worker["result"]
    check(result["identity"] == row["identity"], "Scored checkpoint input identity differs")
    if phase == 331:
        origin = dict(checkpoint_sha256=result["checkpoint_sha256"], state_sha256=result["step600_state_sha256"],
                      observed_seconds=result["curve"][-1]["observed_seconds"])
        saved = report.with_suffix(".private.splat")
    else:
        archive = [point for point in result["archive"] if point["step"] == step]
        check(len(archive) == 1, "Scored snapshot absent from origin worker")
        origin = archive[0]
        if step == 0:
            base, _, _ = inputset()
            saved = base / f'seed-{row["seed"]}' / "initial_state.npz"
        else:
            saved = report.with_suffix(f".step{step}.private.splat")
    check(all(row[key] == origin[key] for key in ("checkpoint_sha256", "state_sha256", "observed_seconds")) and
          digest(saved) == row["checkpoint_sha256"], "Saved checkpoint or observation differs")
    return saved


def verify_state(path, row):
    from mlx_gs.training import practical_checkpoint as codec

    if row["step"] == 0:
        with np.load(path, allow_pickle=False) as tensors:
            ordered = [tensors[key] for key in codec.FIELDS]
            check(len(ordered[0]) == 4096 and all(np.isfinite(t).all() for t in ordered),
                  "Initial snapshot parameters are invalid")
    else:
        header, arrays = codec.load(path, row["identity"])
        ordered = [arrays[f"parameter_{key}"] for key in codec.FIELDS]
        ordered += [arrays[f"{moment}_{key}"] for key in codec.FIELDS for moment in ("m", "v")]
        ordered += [np.array(header["steps"], dtype=np.uint64)] * len(codec.FIELDS)
        ordered += [arrays[key] for key in ("ids", "parents", "score", "observations")]
        check(header["steps"] == row["step"] and header["runtime"]["seed"] == row["seed"],
              "Archived state has different steps or seed")
    check(digest_arrays(np, ordered) == row["state_sha256"], "Archived snapshot state differs")


def verify_selection_bytes(spec):
    base, _, prepared = inputset()
    check(digest(base / "receipt.json") == spec["phase331_inputset_sha256"] and
          prepared["map_receipt_sha256"] == MAP_SHA, "Phase 331 training inputset changed")
    source = reports(spec)
    for row in spec["snapshots"]:
        verify_state(checkpoint(row, source), row)
    return base, source


def jobs(stage):
    check(stage == STAGE, "Unexpected scoring stage")
    spec, selection_sha = selection()
    _, pose_sha = accepted_localization(spec, selection_sha)
    return [
        dict(stage=stage, kind="real", workload="kitchen-final", density="256x192", block=index, mode="paired",
             seed=seed, gpu_ceiling=GPU_CEILING, selection_sha256=selection_sha, localization_sha256=pose_sha,
             snapshots=[s for s in spec["snapshots"] if s["seed"] == seed])
        for index, seed in enumerate(SEEDS)
    ]


def geometry(pose_rows, base, seed):
    path = base / f"seed-{seed}" / "receipt.json"
    record = json.loads(path.read_text())
    center, radius = np.asarray(record["center"], np.float64), record["radius"]
    check(center.shape == (3,) and np.isfinite(center).all() and math.isfinite(radius) and radius > 1e-8,
          "Training camera normalization invalid")
    result = []
    for row in pose_rows:
        rotation, translation = pose(row["qvec"], row["tvec"])
        matrix = np.eye(4, dtype=np.float32)
        matrix[:3, :3] = rotation
        matrix[:3, 3] = (rotation @ center + translation) / radius
        k = raster_intrinsics(row["intrinsics"], row["image_size"], (256, 192))
        result.append((row, matrix, k))
    return result


@contextmanager
def durable_reservation(path, seed, selection_sha, pose_sha):
    def record(target, fields):
        target.write(json.dumps(fields, sort_keys=True, allow_nan=False) + "\n")
        target.flush()
        os.fsync(target.fileno())

    with path.open("x") as stream:
        record(stream, dict(event="reserved", seed=seed, selection_sha256=selection_sha,
                            localization_sha256=pose_sha))
        directory = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
        yield lambda **fields: record(stream, fields)


def metric(mx, target, params, cam):
    from mlx_gs.training.bounded_tiles import render, tile_plan
    from mlx_gs.training.differentiable import project
    from mlx_gs.training.losses import ssim

    means, _, radii, visibility, depths, _ = project(params, cam)
    ids, _ = tile_plan(means, radii, visibility, depths, cam.H, cam.W)
    pixels = render(params, cam)
    mse = mx.mean(mx.square(pixels - target))
    s = ssim(pixels[None], target[None])
    mx.eval(mse, s)
    psnr, similarity = -10 * math.log10(max(mse.item(), 1e-10)), s.item()
    check(math.isfinite(psnr) and math.isfinite(similarity), "Nonfinite final score")
    return dict(psnr=psnr, ssim=similarity, interactions=len(ids), allocator=memory(mx))


def evaluate(mx, job):
    from mlx_gs.training.practical_session import PracticalSession

    spec, selection_sha = selection()
    poses, pose_sha = accepted_localization(spec, selection_sha)
    base, sources = verify_selection_bytes(spec)
    geom = geometry(poses, base, job["seed"])
    labels = {f'{row["evaluation"]}/{row["mode"]}': row["checkpoint_sha256"] for row in job["snapshots"]}
    sessions = {}
    for row in job["snapshots"]:
        path = checkpoint(row, sources)
        if row["step"] == 0:
            from mlx_gs.training.practical_checkpoint import FIELDS
            with np.load(path, allow_pickle=False) as initial:
                params = {k: mx.array(initial[k]) for k in FIELDS}
            check(digest_arrays(np, list(params.values())) == row["state_sha256"], "Loaded initial snapshot differs")
        else:
            session = PracticalSession.load(path, row["identity"])
            check(session.steps == row["step"] and digest_arrays(np, state(session)) == row["state_sha256"],
                  "Loaded final model differs")
            params = session.params
        sessions.setdefault(row["checkpoint_sha256"], params)
    started = RESULTS / f'phase334-kitchen-final-{job["seed"]}.started'
    images = os.environ["KITCHEN_IMAGES_2"]
    scores = {label: [] for label in labels}
    with durable_reservation(started, job["seed"], selection_sha, pose_sha) as record:
        for row, transform, intrinsics in geom:
            name = row["name"]
            admitted = resource(mx)
            record(event="admitted", view=name, resources=admitted)
            cam = camera(mx, transform, intrinsics)
            with patch.dict(os.environ, {"BONSAI_IMAGES_2": images}):
                target = load_target(mx, np, row)
            outcome = {key: metric(mx, target, params, cam) for key, params in sessions.items()}
            each = {label: outcome[key] for label, key in labels.items()}
            for label, score in each.items():
                scores[label].append(dict(view=name, **score))
            record(event="scored", view=name, scores=each)
    return dict(views=len(geom), unique_checkpoints=len(sessions), reservation_sha256=digest(started),
                labels={label: dict(per_view=rows, psnr=mean(r["psnr"] for r in rows),
                                    ssim=mean(r["ssim"] for r in rows)) for label, rows in scores.items()},
                end_resources=resource(mx))


def worker(args):
    require_inherited_lease()
    job = json.loads(args.worker)
    check(job in jobs(STAGE), "Unexpected final scoring worker")
    wheel_inventory = json.loads((args.out.parent / "wheel_cache_manifest.json").read_text())
    check(wheel_inventory == json.loads((DOC / "wheels.json").read_text()) and not wheel_inventory["missing"],
          "Isolated wheels differ")
    sys.path.insert(0, str(ROOT))
    import mlx.core as mx

    mx.set_cache_limit(6 * 2**30)
    try:
        result = evaluate(mx, job)
    finally:
        sleep(4)
    payload = json.dumps(result, sort_keys=True, allow_nan=False).encode()
    write_report(args.out, dict(status="PASS", job=job, invariants=invariants(), runtime=metadata(),
                                dependency_inventory_sha=hash_inventory(inventory()), result=result,
                                output_checksums=dict(metrics=sha256(payload).hexdigest(),
                                                      reservation=result["reservation_sha256"])))


def summarize(rows, stage):
    pairs = {e: [] for e in EVALUATIONS}
    for row in indexed(rows, jobs(stage)).values():
        result = row["result"]
        check(result["views"] == 12, "Final view coverage differs")
        for eval in EVALUATIONS:
            original, candidate = (result["labels"][f"{eval}/{arm}"] for arm in ARMS)
            pairs[eval].append(dict(seed=row["job"]["seed"], original_psnr=original["psnr"],
                                    candidate_psnr=candidate["psnr"], original_ssim=original["ssim"],
                                    candidate_ssim=candidate["ssim"],
                                    psnr_delta=candidate["psnr"]-original["psnr"],
                                    ssim_delta=candidate["ssim"]-original["ssim"]))
    aggregates = {eval: dict(median_psnr_delta=median(p["psnr_delta"] for p in records),
                             minimum_ssim_delta=min(p["ssim_delta"] for p in records))
                  for eval, records in pairs.items()}
    spec, _ = selection()
    ratio = median(spec["replay_elapsed_ratios"].values())
    gates = dict(elapsed=ratio <= REPLAY_ELAPSED_LIMIT, endpoint_psnr=aggregates["endpoint"]["median_psnr_delta"] >= .30,
                 matched_time_psnr=aggregates["matched-time"]["median_psnr_delta"] >= 0.,
                 endpoint_ssim=aggregates["endpoint"]["minimum_ssim_delta"] >= -.005,
                 matched_time_ssim=aggregates["matched-time"]["minimum_ssim_delta"] >= -.005)
    return dict(pairs=pairs, aggregates=aggregates, replay_median_elapsed_ratio=ratio,
                replay_elapsed_limit=REPLAY_ELAPSED_LIMIT, gates=gates, qualified=all(gates.values()))


def main():
    cli = parser()
    cli.add_argument("--verify-selection", action="store_true")
    args = cli.parse_args()
    if args.worker:
        sys.exit(worker(args))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.verify_selection:
        spec, sha = selection()
        verify_selection_bytes(spec)
        write_report(args.out, dict(status="PASS", scope="validated frozen checkpoint bytes without pixels",
                                     selection_sha256=sha, snapshots=len(spec["snapshots"])))
        return 0
    check(args.resume_from is None and args.stop_after is None, "Final scoring requires one fresh full matrix")
    with (patch.object(admission, "CEILING", GPU_CEILING),
          patch.object(training_lease, "stable_gate", shared_admission)):
        return campaign(args, STAGE, Path(__file__).name, jobs, summarize, (
            *SOURCES, CONTRACT, "freeze_phase334_kitchen_scoring.py",
            "run_phase295_control.py", "run_phase297_replay.py", "run_phase317_318_frozen.py",
            "run_phase331_kitchen_three_arm.py", "phase295_prepare_sh0.py", "run_phase181_matched_capacity.py",
            "phase291_320/phase328_kitchen_metadata_split.json", "phase291_320/wheels.json",
            "phase291_320/phase331_kitchen_three_arm_readback.json",
        ))


def shared_admission(*arguments, **options):
    try:
        return admission.stable_gate(*arguments, **options)
    except RuntimeError as exc:
        if str(exc) != "GPU admission did not obtain two consecutive readings at or below 35%":
            raise
        raise RuntimeError(f"GPU admission did not obtain two consecutive readings at or below {GPU_CEILING}%") from exc


if __name__ == "__main__":
    sys.exit(main())
