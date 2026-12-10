"""Bind Kitchen timing phases and choose shared-state M4 cases without opening pixels."""

import argparse
from collections import Counter
import json
from pathlib import Path
import os
from statistics import median, quantiles
import sys

import numpy as np

from freeze_phase334_kitchen_scoring import checked_report
from qualification_common import HERE, ROOT, digest, write_report
from run_phase297_replay import check
from run_phase331_kitchen_three_arm import inputset, view_sets
from run_phase334_kitchen_final import checkpoint, verify_state


SEED = 20402
SEEDS = (20402, 20403, 20404)
BASE = "original-filename"
DETERMINISTIC = "derivative-filename"
SHUFFLED = "derivative-shuffle"
SOURCES = {
    331: ("phase331_kitchen_three_arm_readback.json", "b87769f88928baa348bf01bb9468d56cbf007e64e02a5515a8ae959b534381fb"),
    332: ("phase332_kitchen_archive_replay_readback.json", "324474553ad28b02d4a3ef63dedfbba084d4f72c7701fea1b9fe95207defca5d"),
}
ANCHOR_STEP = 600


def origin(phase):
    filename, public_sha = SOURCES[phase]
    public_path = HERE / "phase291_320" / filename
    report = Path(os.environ[f"KITCHEN_PHASE{phase}_REPORT"])
    check(digest(public_path) == public_sha, "Published timing source differs")
    evidence = json.loads(public_path.read_text())
    check(digest(report) == evidence["report_sha256"], "Private timing source differs")
    source = checked_report(report, phase)
    known = {(row["seed"], row.get("mode", row.get("arm"))): row["worker_sha256"] for row in evidence["workers"]}
    workers = {}
    for row in source[0]["workers"]:
        job = row["result"]["job"]
        key = job["seed"], job["mode"]
        path = source[1] / (row["name"] + ".json")
        check(key not in workers and digest(path) == known[key] == row["checkpoint"]["report_sha"],
              "Measured worker binding differs")
        workers[key] = row
    return evidence, source, workers


def timing(result):
    steps = result["steps"]
    check([row["step"] for row in steps] == list(range(1, 601)), "Training timing sequence differs")
    seconds = [row["ms"]/1000 for row in steps]
    check(all(np.isfinite(seconds)) and min(seconds) > 0, "Training timing samples differ")
    warm = [value for index, value in enumerate(seconds, 1) if index > 5 and index % 120]
    development = sum(row["observed_seconds"]-row["model_ready_seconds"] for row in result["curve"])
    elapsed = result["elapsed_seconds"]
    check(np.isfinite(elapsed) and 0 < sum(seconds) <= elapsed and development >= 0, "Clock boundary differs")
    return dict(elapsed_seconds=elapsed, step_seconds=sum(seconds), dev_seconds=development,
                remaining_seconds=elapsed-sum(seconds)-development, warm_median_ms=median(warm)*1000,
                warm_p95_ms=quantiles(warm, n=100, method="inclusive")[94]*1000,
                median_population=median(row["population"] for row in steps),
                edit_seconds=sum(seconds[i-1] for i in (120, 240, 360, 480, 600)))


def contrast(workers, first, second):
    rows = []
    for seed in SEEDS:
        base, candidate = [workers[seed, arm]["result"]["result"] for arm in (first, second)]
        names = [[step["view"] for step in route["steps"]] for route in (base, candidate)]
        check(Counter(names[0]) == Counter(names[1]) and
              all(base[key] == candidate[key] for key in ("identity", "cloud_sha256", "prepared_arrays_sha256", "initial")),
              "Within-seed prepared inputs or 600-step exposure counts differ")
        exact_order = names[0] == names[1]
        check(exact_order == (second == DETERMINISTIC), "Camera-order contrast differs")
        metrics = [timing(route) for route in (base, candidate)]
        delta = {k: metrics[1][k] - metrics[0][k] for k in metrics[0]}
        rows.append(dict(seed=seed, same_initial_state=True, same_exposure_counts=True,
                         same_camera_order=exact_order, same_state_at_each_step=False, base=metrics[0],
                         candidate=metrics[1], delta=delta,
                         elapsed_ratio=metrics[1]["elapsed_seconds"]/metrics[0]["elapsed_seconds"]))
    return rows


def state_fixture():
    from mlx_gs.training import practical_checkpoint as codec

    evidence, original, workers = origin(332)
    row = workers[SEED, SHUFFLED]
    worker = row["result"]["result"]
    selected, = [entry for entry in worker["archive"] if entry["step"] == ANCHOR_STEP]
    spec = dict(seed=SEED, mode=SHUFFLED, source_phase=332, identity=worker["identity"],
                worker_sha256=row["checkpoint"]["report_sha"], **selected)
    saved = checkpoint(spec, {332: original})
    verify_state(saved, spec)
    header, arrays = codec.load(saved, spec["identity"])
    base, protocol, inp = inputset()
    train, _ = view_sets(protocol)
    params_file = base / f"seed-{SEED}" / "initial_state.npz"
    check(digest(base / "receipt.json") == evidence["phase331_inputset_sha256"] and
          digest(params_file) == inp["bundles"][str(SEED)]["initial_state_sha256"] and
          header["steps"] == ANCHOR_STEP and len(train) == 255, "Timing camera source differs")
    with np.load(params_file, allow_pickle=False) as params:
        poses, intrinsics = (params[key][:255] for key in ("W2C", "intrinsics"))
    return spec, saved, arrays, train, poses, intrinsics


def projected_counts(arrays, poses, intrinsics):
    f32 = np.float32
    means, scales, quaternions = [arrays["parameter_" + name] for name in ("means", "scales", "quaternions")]
    q = quaternions / np.sqrt(np.sum(quaternions**2, axis=1, keepdims=True) + f32(1e-12))
    w, x, y, z = q.T
    rotation = np.stack((1-2*(y*y+z*z), 2*(x*y-w*z), 2*(x*z+w*y),
                         2*(x*y+w*z), 1-2*(x*x+z*z), 2*(y*z-w*x),
                         2*(x*z-w*y), 2*(y*z+w*x), 1-2*(x*x+y*y)), axis=1).reshape(-1, 3, 3)
    factors = rotation * np.exp(scales)[:, None, :]
    variance = factors @ factors.transpose(0, 2, 1)
    world = np.concatenate((means, np.ones((len(means), 1), dtype=f32)), axis=1)
    result = []
    for index, (pose, intr) in enumerate(zip(poses, intrinsics, strict=True)):
        fx, fy, cx, cy = intr.astype(f32)
        with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
            x, y, z = (pose @ world.T)[:3]
        visible = z > f32(.01)
        depth = np.where(visible, z, f32(1))
        pixels = np.stack((fx*x/depth+cx, fy*y/depth+cy), axis=1)
        jacobian = np.zeros((len(means), 2, 3), dtype=f32)
        jacobian[:, 0, 0], jacobian[:, 1, 1] = fx/depth, fy/depth
        jacobian[:, 0, 2], jacobian[:, 1, 2] = -fx*x/depth**2, -fy*y/depth**2
        basis = jacobian @ pose[:3, :3]
        cov = basis @ variance @ basis.transpose(0, 2, 1) + np.eye(2, dtype=f32)*f32(.3)
        a, b, c, d = cov.reshape(-1, 4).T
        mid = (a+d)*f32(.5)
        eigen = mid+np.sqrt(np.maximum(f32(1e-10), mid*mid-(a*d-b*c)))
        radius = np.clip(np.ceil(f32(3)*np.sqrt(np.maximum(f32(1e-10), eigen))), 0, 1000)[:, None]
        check(np.isfinite(pixels).all() and np.isfinite(radius).all() and np.any(visible), "Invalid projected camera")
        lo = np.clip(np.floor((pixels-radius)/16), 0, [15, 11])
        hi = np.clip(np.floor((pixels+radius)/16), 0, [15, 11])
        count = int(np.prod(hi[visible]-lo[visible]+1, axis=1).sum())
        edge = (np.max(z[visible])-np.min(z))/(np.max(z)-np.min(z)+f32(1e-6))*f32(0xFFFFFFFF)
        check(0 < count <= 2_000_000 and edge < 2**32, "Fixed checkpoint falls outside its legacy tile envelope")
        result.append(dict(view_index=index, cpu_projected_interactions=count))
    return sorted(result, key=lambda row: (row["cpu_projected_interactions"], row["view_index"]))


def evidence():
    p331, _, first = origin(331)
    p332, _, second = origin(332)
    anchor, _, geometry, _, poses, intrinsics = state_fixture()
    count = projected_counts(geometry, poses, intrinsics)
    picks = [dict(row, footprint=tag) for tag, row in zip(("low", "middle", "high"),
                                                         (count[0], count[len(count)//2], count[-1]), strict=True)]
    return dict(phase=349, status="VERIFIED", scope="CPU clocks and exact shared training-state selection",
                phase331_report_sha256=p331["report_sha256"], phase332_report_sha256=p332["report_sha256"],
                phase331_same_order_descriptive=contrast(first, BASE, DETERMINISTIC),
                phase332_matched_exposure_counts_descriptive=contrast(second, BASE, SHUFFLED),
                anchor=anchor, anchor_population=len(geometry["ids"]), observed_train_roles=len(count),
                frozen_cases=picks, source_image_reads=0, dev_reads=0, final_reads=0, physical_gpu_runs=0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(ROOT))
    check(not args.out.exists(), "Timing evidence output already exists")
    write_report(args.out, evidence())
    print(digest(args.out))
