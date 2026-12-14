"""Independent binary and immutable SQLite Room check. No image or PyCOLMAP imports."""
import argparse
from collections import Counter, defaultdict
from contextlib import closing
from hashlib import sha256
from itertools import combinations
import json
import math
import os
from pathlib import Path
import sqlite3
import struct

import numpy as np


HERE = Path(__file__).resolve().parent
SPLIT = "adce91b1fb6ee72c700b60c729d5942db96ab9ceb0348292dbe07593f28f8952"
PINS = "59f65b141f17213e3d8d133f17fe4949106f84826f2aa2a425705764695af40f"
DB = "db322cc805d886b8951fda9ad46520d59eeb0af2a4577d74a433aaec55ab4a7c"
MATCHED = "11bf7c7ec6122c542b8997e0bca5fd01704ae22ca0f278c2ae6e45e201e493f6"
MAPPER = "2025e5d4c7ed7efdf179e6071cb0872c389c5c9e5d81cb16ca4c782449dd0794"
FILES = ("cameras", "images", "points3D", "frames", "rigs")
FEATURE = np.dtype([("xy", "<f8", (2,)), ("pid", "<i8")])
TAIL = {f"DSCF{i}.JPG" for i in range(4973, 4977)}


def check(ok, label):
    if not ok:
        raise ValueError(label)


def digest(path):
    check(path.is_file() and not path.is_symlink(), "Missing or linked file")
    with path.open("rb") as stream:
        return sha256_stream(stream)


def sha256_stream(stream):
    h = sha256()
    for block in iter(lambda: stream.read(1 << 20), b""):
        h.update(block)
    return h.hexdigest()


def unpack(stream, fmt):
    record = struct.Struct("<" + fmt)
    return record.unpack(stream.read(record.size))


def verified_json(path, pin):
    payload = path.read_bytes()
    check(sha256(payload).hexdigest() == pin, "Control changed")
    return json.loads(payload)


def inputs(original, db):
    split = verified_json(HERE / "phase325_room_metadata_split.json", SPLIT)["views"]
    check(Counter(v["role"] for v in split) == {"train": 255, "dev": 15, "final": 41}, "Split")
    training = sorted(v["name"] for v in split if v["role"] == "train")
    check([v["name"] for v in json.loads((original / "staged.json").read_bytes())["training_views"]]
          == training, "Staged role inventory")
    names = dict(db.execute("SELECT image_id, name FROM images WHERE camera_id=1"))
    check(sorted(names.values()) == training and db.execute("SELECT count(*) FROM images").fetchone() == (255,),
          "Database camera identities")
    kp = dict(db.execute("SELECT image_id, rows FROM keypoints"))
    check(kp.keys() == names.keys() and sum(kp.values()) == 1272470 and
          kp == dict(db.execute("SELECT image_id, rows FROM descriptors")), "Feature population")
    for table, nonempty in [("matches", 1587), ("two_view_geometries", 1226)]:
        pairs = list(db.execute(f"SELECT pair_id, rows FROM {table}"))
        check(len(pairs) == 1785 and sum(n > 0 for _, n in pairs) == nonempty, "Pair count")
        for pair, _ in pairs:
            i, j = divmod(pair, 2147483647)
            check(i in names and j in names and i < j, "Pair outside training")
    return names, kp


def pose(rt):
    check(np.isfinite(rt).all() and abs(np.linalg.norm(rt[:4]) - 1) <= 1e-8, "Pose")
    w, x, y, z = rt[:4]
    skew = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + 2 * (w * skew + skew @ skew), np.array(rt[4:])


def frames(folder):
    check(struct.unpack("<QIIII", (folder / "rigs.bin").read_bytes()) == (1, 1, 1, 0, 1), "Rig")
    poses, ids = {}, set()
    with (folder / "frames.bin").open("rb") as stream:
        n, = unpack(stream, "Q")
        check(0 < n <= 255, "Frame count")
        for _ in range(n):
            fid, rig, *rt, count, typ, sensor, key = unpack(stream, "II7dIIIQ")
            check((rig, count, typ, sensor) == (1, 1, 0, 1) and fid not in ids and key not in poses, "Frame")
            ids.add(fid)
            poses[key] = pose(rt)
        check(not stream.read(1), "Trailing frames")
    return poses


def observations(folder, db, names, kp):
    poses, seen, entries = frames(folder), set(), {}
    with (folder / "images.bin").open("rb") as stream:
        check(unpack(stream, "Q") == (len(poses),), "Image count")
        for _ in poses:
            key, *rt, cid = unpack(stream, "I7dI")
            check(key not in seen and key in names and key in poses and cid == 1, "Image camera or role")
            seen.add(key)
            expected = names[key].encode() + b"\0"
            check(stream.read(len(expected)) == expected, "Image identity")
            check(all(np.allclose(x, y, rtol=0, atol=1e-10) for x, y in zip(poses[key], pose(rt))),
                  "Frame pose mismatch")
            n, = unpack(stream, "Q")
            check(n == kp[key], "Feature count")
            rows = np.fromfile(stream, FEATURE, count=n)
            cols, data = db.execute("SELECT cols, data FROM keypoints WHERE image_id=?", (key,)).fetchone()
            check(len(rows) == n and np.isfinite(rows["xy"]).all() and
                  np.array_equal(rows["xy"], np.frombuffer(data, "<f4").reshape(n, cols)[:, :2]) and
                  np.all(rows["pid"] >= -1), "Feature coordinate or index mismatch")
            for idx in np.flatnonzero(rows["pid"] >= 0):
                entries[key, int(idx)] = int(rows["pid"][idx])
        check(not stream.read(1), "Trailing images")
    return poses, entries


def points(folder, obs):
    xyz, tracks, errors, by_image = {}, {}, [], defaultdict(list)
    outstanding = obs.copy()
    with (folder / "points3D.bin").open("rb") as stream:
        n, = unpack(stream, "Q")
        check(4096 <= n <= len(obs) // 2, "Point count")
        for _ in range(n):
            pid, x, y, z, _, _, _, error, count = unpack(stream, "Q3d3BdQ")
            check(pid not in xyz and 2 <= count <= len(outstanding) and error >= 0, "Point record")
            xyz[pid] = (x, y, z)
            errors.append(error)
            links = unpack(stream, f"{2 * count}I")
            tracks[pid] = set(links[::2])
            check(len(tracks[pid]) >= 2, "Single-camera track")
            for key, idx in zip(links[::2], links[1::2]):
                check(outstanding.pop((key, idx), None) == pid, "Track backlink")
                by_image[key].append((pid, idx))
        check(not stream.read(1) and not outstanding, "Unlinked observations or trailing points")
    check(np.isfinite(errors).all() and np.isfinite(list(xyz.values())).all(), "Nonfinite landmarks")
    return xyz, tracks, errors, by_image


def residuals(key, db, intr, rt, links, xyz):
    cols, data = db.execute("SELECT cols, data FROM keypoints WHERE image_id=?", (key,)).fetchone()
    src = np.frombuffer(data, "<f4").reshape(-1, cols)
    R, t = rt
    camera = np.array([xyz[pid] for pid, _ in links]) @ R.T + t
    check(np.all(camera[:, 2] != 0), "Zero depth")
    delta = camera[:, :2] / camera[:, 2:] * intr[:2] + intr[2:] - src[[idx for _, idx in links], :2]
    errors = np.linalg.norm(delta, axis=1)
    check(np.isfinite(errors).all(), "Invalid residuals")
    return errors, camera[:, 2] > 0


def inspect(folder, db, names, kp, primary, pins=None):
    check(folder.resolve(strict=True) == folder, "Linked model folder")
    hashes = {name: digest(folder / (name + ".bin")) for name in FILES}
    check(not pins or hashes == pins, "Source model pin")
    *layout, fx, fy, cx, cy = struct.unpack("<QiiQQ4d", (folder / "cameras.bin").read_bytes())
    intr = [fx, fy, cx, cy]
    check(layout == [1, 1, 1, 1557, 1038] and np.isfinite(intr).all() and min(fx, fy) > 0 and
          (cx, cy) == (778.5, 519.), "Shared PINHOLE calibration")
    poses, obs = observations(folder, db, names, kp)
    xyz, tracks, stored, rows = points(folder, obs)
    check(poses.keys() == rows.keys(), "Unobserved pose")
    primary = primary if primary is not None else set(poses)
    inliers, report, errors = defaultdict(set), {}, {}
    sums, counts = defaultdict(float), Counter()
    for key, links in rows.items():
        e, positive = residuals(key, db, intr, poses[key], links, xyz)
        errors[key] = e, positive
        for (pid, _), distance, ok in zip(links, e, positive & (e <= 4), strict=True):
            sums[pid] += float(distance)
            counts[pid] += 1
            if ok:
                inliers[pid].add(key)
    # xyz and stored were decoded in the same point-record order.
    measured = np.array([sums[pid] / counts[pid] for pid in xyz])
    discrepancy = float(np.max(np.abs(measured - stored)))
    graph = defaultdict(set)
    for track in tracks.values():
        first = min(track)
        graph[first].update(track)
        for key in track:
            graph[key].add(first)
    reached, queue = set(), {min(poses)}
    while queue:
        key = queue.pop()
        reached.add(key)
        queue.update(graph[key] - reached)
    check(len(reached) == len(poses), "Disconnected map")
    for key, links in rows.items():
        e, positive = errors[key]
        landmarks = {pid for pid, _ in links}
        good = {pid for pid in landmarks if key in inliers[pid]}
        anchored = [inliers[pid] & (primary - {key}) for pid in good]
        report[names[key]] = dict(observations=len(links), distinct=len(landmarks), inliers=len(good),
                                  linked=sum(bool(z) for z in anchored), anchors=len(set().union(*anchored)),
                                  fraction=len(good)/len(landmarks), positive=bool(positive.all()),
                                  p95=float(np.percentile(e, 95)))
    limits = dict(registered=len(poses), points=len(xyz), observations=len(obs), intrinsics=intr,
                  mean=float(np.mean(stored)), p95=float(np.percentile(stored, 95)),
                  measured_mean=float(measured.mean()), measured_p95=float(np.percentile(measured, 95)),
                  max_point_error_difference_px=discrepancy,
                  nonpositive=sum(int((~mask).sum()) for _, mask in errors.values()),
                  tail={k: v for k, v in report.items() if k >= "DSCF4971.JPG"}, sha256=hashes)
    check(hashes == {name: digest(folder / (name + ".bin")) for name in FILES}, "Model changed during audit")
    return poses, obs, limits


def orientation_bound(primary, secondary):
    a, x, _ = primary
    b, y, _ = secondary
    counts = Counter(i for i, _ in x.keys() & y.keys())
    shared = sorted(a.keys() & b.keys())
    check(len(shared) == 20 and sum(counts.values()) == 5963, "Shared tracks changed")
    eligible = [i for i in shared if counts[i] >= 30]
    compatible = set()
    for i, j in combinations(shared, 2):
        # Relative rotations are invariant to a global similarity. Two camera
        # residuals of at most 5 degrees imply a discrepancy at most 10.
        relative = a[i][0] @ a[j][0].T @ b[j][0] @ b[i][0].T
        angle = math.degrees(math.acos(np.clip((np.trace(relative)-1)/2, -1, 1)))
        if angle <= 10 + 1e-8:
            compatible.add((i, j))

    def bound(pool):
        for n in range(len(pool), 0, -1):
            for subset in combinations(pool, n):
                if all(pair in compatible for pair in combinations(subset, 2)):
                    return n
        return 0

    return dict(shared=len(shared), eligible=len(eligible), observations=sum(counts.values()),
                max_all=bound(shared), max_eligible=bound(eligible), required=15)


def adjacency(poses, names):
    """Diagnostic only. Sort by the frozen image names, never by database IDs."""
    ordered = sorted(poses, key=names.get)
    centers = np.array([-poses[i][0].T @ poses[i][1] for i in ordered])
    rms = float(np.sqrt(np.mean(np.sum((centers - centers.mean(axis=0))**2, axis=1))))
    distances = np.linalg.norm(np.diff(centers, axis=0), axis=1)
    check(np.isfinite(distances).all() and len(distances) and math.isfinite(rms), "Invalid trajectory")
    # Normalize to remove global map scale. A zero-radius track is fully collapsed.
    normalized = distances / rms if rms else np.zeros_like(distances)
    quantiles = (0, 1, 5, 10, 25, 50, 75, 90, 95, 99, 100)
    small = normalized < .001
    bounds = np.flatnonzero(np.diff(np.r_[False, small, False])).reshape(-1, 2)
    runs = [dict(first=names[ordered[i]], last=names[ordered[j]], edges=int(j-i),
                 max_normalized_step=float(normalized[i:j].max())) for i, j in bounds]
    return dict(views=len(ordered), rms_radius=rms, edges=len(distances), threshold_fraction=.001,
                percentiles=list(quantiles), step_map_units=np.percentile(distances, quantiles).tolist(),
                step_over_radius=np.percentile(normalized, quantiles).tolist(),
                collapsed_edges=int(small.sum()), collapsed_runs=runs,
                longest_run=max((row["edges"] for row in runs), default=0))


def trajectory(poses, secondary, names):
    def center(rt):
        R, t = rt
        return -R.T @ t

    def spread(points):
        dist = np.linalg.norm(points - points.mean(axis=0), axis=1)
        return float(np.sqrt(np.mean(dist**2)))

    def summary(keys):
        ordered = sorted(keys, key=names.get)
        if len(ordered) < 2:
            return None
        centers = np.array([center(poses[i]) for i in ordered])
        step = np.linalg.norm(np.diff(centers, axis=0), axis=1)
        return dict(views=len(keys), rms_radius=spread(centers), median_step=float(np.median(step)),
                    minimum_step=float(min(step)))

    shared = poses.keys() & secondary.keys()
    ratios = []
    for i, j in combinations(shared, 2):
        divisor = np.linalg.norm(center(secondary[i]) - center(secondary[j]))
        if divisor:
            ratios.append(np.linalg.norm(center(poses[i]) - center(poses[j])) / divisor)
    earlier = summary([k for k in poses if names[k] < "DSCF4950.JPG"])
    later = summary([k for k in poses if names[k] >= "DSCF4950.JPG"])
    step_ratio = None
    if earlier and later and earlier["median_step"]:
        step_ratio = later["median_step"] / earlier["median_step"]
    return dict(adjacent=adjacency(poses, names), before_4950=earlier, from_4950=later, median_step_ratio=step_ratio,
                overlap=summary(shared), secondary_scale_p10_50_90=np.percentile(ratios, [10, 50, 90]).tolist()
                if ratios else None)


def gates(candidate, primary, names):
    poses, _, stats = candidate
    baseline = primary[2]
    checks = dict(training=set(poses) == set(names),
                  stored_error_identity=stats["max_point_error_difference_px"] <= 1e-6,
                  mean=max(stats["mean"], stats["measured_mean"]) <= baseline["mean"] + 0.25,
                  p95=max(stats["p95"], stats["measured_p95"]) <= baseline["p95"] + 0.75)
    for name in sorted(TAIL):
        row = stats["tail"].get(name)
        checks[name] = bool(row and row["distinct"] >= 50 and row["linked"] >= 30 and row["anchors"] >= 2
                            and row["positive"] and row["fraction"] >= .5 and row["p95"] <= 4)
    return checks


def candidate_check(folder, pin, phase, input_pin, db, names, kp, primary):
    receipt = folder / "receipt.json"
    check(not receipt.is_symlink() and not (folder / "failure.json").exists(), "Linked or failed attempt")
    proof = verified_json(receipt, pin)
    check(proof["status"] == "PASS" and proof["phase"] == phase and proof["heldout_reads"] == 0 and
          proof["source_sha256"] == MAPPER and proof["input_sha256"] == input_pin and
          proof["registered_names"] == sorted(names.values()) and not proof["missing_training_names"] and
          proof["single_camera_tracks"] == 0 and proof["quality"]["passed"] is True and
          0 < proof["elapsed_seconds"] <= 1800, "Unqualified reconstruction receipt")
    if phase == "475F":
        check(proof["mapper_db_sha256"] == MATCHED and proof["train_reads"] == 0, "Refinement provenance")
    else:
        check(proof["train_reads"] == 255 and proof["inventory"]["images"] == 255, "Training staging")
    result = inspect(folder / "sparse/0", db, names, kp, set(primary[0]))
    stats = result[2]
    check(proof["hashes"] == {k + ".bin": v for k, v in stats["sha256"].items()} and
          proof["points"] == stats["points"] and proof["observations"] == stats["observations"] and
          proof["camera"]["params"] == stats["intrinsics"] and
          abs(proof["quality"]["reprojection_mean_pixels"] - stats["mean"]) < 1e-8 and
          abs(proof["quality"]["point_error_p95_pixels"] - stats["p95"]) < 1e-8 and
          digest(receipt) == pin, "Receipt and serialized model differ")
    stats.update(receipt_sha256=pin, phase=phase, input_sha256=input_pin)
    return result, gates(result, primary, names)


def audit(original, candidate, pin=None, registration=None):
    pins = verified_json(HERE / "phase326_submap_alignment_independent_failure.json", PINS)["source_models_sha256"]
    path = original / "training.db"
    check(digest(path) == DB and not (original / "training.db-wal").stat().st_size, "Original database changed")
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro&immutable=1", uri=True)) as db:
        names, kp = inputs(original, db)
        p = inspect(original / "models/0", db, names, kp, None, pins["0"])
        q = inspect(original / "models/1", db, names, kp, set(p[0]), pins["1"])
        check([len(p[0]), len(q[0]), len(p[1]), len(q[1])] == [251, 24, 310412, 28227] and
              {names[k] for k in names.keys() - p[0].keys()} == TAIL and
              set(p[0]) | set(q[0]) == set(names), "Original coverage")
        check(all(digest(original / "sparse/0" / (k + ".bin")) == v for k, v in pins["0"].items()),
              "Selected primary differs")
        report = dict(phase="475G", scope="serialized_geometry", status="CONTROLS_ONLY", pixel_reads=0,
                      source_sha256=digest(Path(__file__)), database_sha256=DB, split_sha256=SPLIT,
                      primary=p[2], secondary=q[2], compatibility=orientation_bound(p, q),
                      primary_spread=trajectory(p[0], q[0], names), secondary_spread=trajectory(q[0], q[0], names))
        if candidate is not None:
            check(digest(HERE / "phase475_reconstruct.py") == MAPPER, "Mapper source changed")
            phase, input_pin = "475E", MATCHED
            if registration is not None:
                check(registration.name == "receipt.json" and registration.parent != candidate,
                      "Expected separate registration receipt")
                phase, input_pin = "475F", digest(registration)
                seed, prior_checks = candidate_check(registration.parent, input_pin, "475E", MATCHED,
                                                     db, names, kp, p)
                report.update(registration=seed[2], registration_gates=prior_checks)
            result, checks = candidate_check(candidate, pin, phase, input_pin, db, names, kp, p)
            if registration is not None:
                checks["registration"] = all(prior_checks.values())
            report.update(candidate=result[2], gates=checks, candidate_spread=trajectory(result[0], q[0], names),
                          status="PASS" if all(checks.values()) else "REJECTED")
    check(digest(path) == DB, "Original database changed during audit")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original-run", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, help="Directory containing sparse/0. Omit to audit controls only.")
    parser.add_argument("--receipt-sha256", help="Required SHA-256 of candidate/receipt.json")
    parser.add_argument("--registration", type=Path, help="Required for 475F only. Path to 475E receipt.json")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    os.umask(0o077)
    check(not os.path.lexists(args.out), "Use a fresh report path")
    original = args.original_run.resolve(strict=True)
    candidate = args.candidate.absolute() if args.candidate else None
    registration = args.registration.absolute() if args.registration else None
    if bool(candidate) != bool(args.receipt_sha256) or (registration and not candidate):
        parser.error("Pass --candidate and --receipt-sha256 together, plus --registration for 475F")
    try:
        report = audit(original, candidate, args.receipt_sha256, registration)
    except (OSError, ValueError, KeyError, TypeError, struct.error, sqlite3.Error) as exc:
        report = dict(phase="475G", status="ERROR", error_type=type(exc).__name__,
                      error=str(exc), source_sha256=digest(Path(__file__)))
    with args.out.open("x") as stream:
        json.dump(report, stream, allow_nan=False, sort_keys=True)
        stream.write("\n")
    print(report["status"], digest(args.out))
    return 0 if report["status"] in {"CONTROLS_ONLY", "PASS"} else 1


if __name__ == "__main__":
    raise SystemExit(main())
