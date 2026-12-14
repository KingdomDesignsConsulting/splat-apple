"""Read-only training-map diagnostics. No feature extraction or camera transfer."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import merge_phase326_room_submaps as gate
from phase295_prepare_sh0 import count, digest, read_map, require, unpack

RUN = "phase326-room-20261209-203629"
FAILED = "59f65b141f17213e3d8d133f17fe4949106f84826f2aa2a425705764695af40f"


def load(folder):
    cameras, xyz, _, ids, _, _ = read_map(folder)
    points = dict(zip(ids.tolist(), xyz, strict=True))
    rows = {}
    with (folder / "cameras.bin").open("rb") as stream:
        require(count(stream, 1) == 1, "Expected a single calibration")
    with (folder / "images.bin").open("rb") as stream:
        for _ in range(count(stream, 255)):
            key = unpack(stream, "i7di")[0]
            name = bytearray()
            while len(name) < 4096:
                char = stream.read(1)
                require(char, "Truncated name")
                if char == b"\0":
                    break
                name.extend(char)
            (r, t), (intr, w, h) = cameras[name.decode()]
            n = count(stream, 1_000_000)
            features = np.fromfile(stream, [("xy", "<f8", (2,)), ("id", "<i8")], count=n)
            require(len(features) == n and (w, h) == (1557, 1038), "Unexpected observation table")
            rows[key] = (name.decode(), r, -r.T @ t, intr, features)
        require(not stream.read(1), "Trailing image data")
    return rows, points


def inventory(root):
    prior = HERE / "phase326_submap_alignment_independent_failure.json"
    require(digest(prior) == FAILED, "Rejected control differs")
    rejected = json.loads(prior.read_bytes())
    require(digest(Path(gate.__file__)) == rejected["runner_sha256"] and
            rejected["source_models_sha256"] == gate.MODEL_PINS, "Gate or map identity changed")
    run = root / RUN
    db = gate.authenticate_source(run)
    train = set(gate.original.split(HERE / "phase325_room_metadata_split.json"))
    a, ap = load(run / "models/0")
    b, bp = load(run / "models/1")
    common = sorted(a.keys() & b.keys())
    require((len(a), len(b), len(common)) == (251, 24, 20) and
            {v[0] for v in [*a.values(), *b.values()]} == train, "Unexpected training cohort")
    centers = np.array([a[i][2] for i in sorted(a)])
    radius = float(np.linalg.norm(centers - centers.mean(0), axis=1).max())
    require(np.isfinite(radius) and radius > 0, "Invalid primary radius")
    observations, pairs = [], set()
    for key in common:
        name, ra, ca, ka, u = a[key]
        other, rb, cb, kb, v = b[key]
        require(name == other and np.array_equal(u["xy"], v["xy"]), "Feature coordinates differ")
        keep = (u["id"] >= 0) & (v["id"] >= 0)
        rows = list(zip(u["id"][keep].tolist(), v["id"][keep].tolist(), strict=True))
        pairs.update(rows)
        xa = np.array([ap[i] for i, _ in rows]).reshape(-1, 3)
        xb = np.array([bp[j] for _, j in rows]).reshape(-1, 3)
        observations.append((ra, ca, ka, rb, cb, kb, xa, xb, u["xy"][keep]))
    counts = [len(row[-1]) for row in observations]
    require(sum(counts) == 5963, "Shared feature count changed")
    summary = dict(primary=len(a), secondary=len(b), shared=len(common), missing=len(b)-len(common),
                   primary_points=len(ap), secondary_points=len(bp), radius=radius,
                   observations=sum(counts), per_camera=counts, unique_pairs=len(pairs),
                   distinct_primary=len({i for i, _ in pairs}), distinct_secondary=len({j for _, j in pairs}),
                   primary_intrinsics=observations[0][2].tolist(), secondary_intrinsics=observations[0][5].tolist(),
                   support_ceiling=sum(c >= gate.MIN_FEATURES for c in counts),
                   prior_failure_sha256=FAILED, prior_similarity_returned=rejected["similarity_returned"],
                   gate=rejected["predeclared_gates"], database_sha256=db["post_mapping_sha256"],
                   source_models_sha256=gate.MODEL_PINS, split_sha256=gate.original.MANIFEST_SHA256)
    ordered = sorted(pairs)
    return summary, observations, np.array([ap[i] for i, _ in ordered]), np.array([bp[j] for _, j in ordered])

def proper_rotation(matrix):
    u, _, vt = np.linalg.svd(matrix)
    return u @ np.diag([1., 1., np.sign(np.linalg.det(u @ vt))]) @ vt


def fit_landmarks(a, b):
    """Map b to a. Least median of 3D residuals, then 70% trimmed refinement."""
    def solve(indices):
        x, y = a[indices], b[indices]
        cx, cy = x.mean(0), y.mean(0)
        x, y = x-cx, y-cy
        require(np.linalg.matrix_rank(y) >= 2, "Degenerate landmark sample")
        rotation = proper_rotation(x.T @ y)
        scale = float(np.sum((y @ rotation.T)*x) / np.sum(y*y))
        return scale, rotation, cx-scale*(rotation @ cy)

    def errors(sim):
        s, r, t = sim
        return np.linalg.norm(s*(b @ r.T)+t-a, axis=1)

    rng = np.random.default_rng(17)
    samples = [np.arange(len(a))]
    samples.extend(rng.choice(len(a), 4, replace=False) for _ in range(1024))
    best = min(map(solve, samples), key=lambda sim: np.median(errors(sim)))
    for _ in range(10):
        best = solve(np.argsort(errors(best), kind="stable")[:int(.70*len(a))])
    return best, dict(samples=len(samples), trimmed_steps=10, median_3d=float(np.median(errors(best))))


def fit_cameras(observations):
    """Use only shared W2C orientations and centers. No feature, landmark or gate feedback."""
    a = np.array([row[1] for row in observations])
    b = np.array([row[4] for row in observations])
    votes = np.array([row[0].T @ row[3] for row in observations])
    rotation = proper_rotation(np.median(votes, axis=0))
    i, j = np.triu_indices(len(a), 1)
    da, db = np.linalg.norm(a[i]-a[j], axis=1), np.linalg.norm(b[i]-b[j], axis=1)
    valid = (da > 0) & (db > 0)
    scale = float(np.median(da[valid]/db[valid]))
    translation = np.median(a-scale*(b @ rotation.T), axis=0)
    return (scale, rotation, translation), dict(rotations=len(a), center_pairs=int(valid.sum()))


def score(root, wheel, sim):
    # Reuse Phase 326 scoring verbatim. Only the source of its proposed Sim(3) changes.
    from types import SimpleNamespace
    gate.original.authenticate_pycolmap(wheel)
    import pycolmap as pc
    require(pc.__version__ == gate.original.PYCOLMAP_VERSION, "Unexpected PyCOLMAP")
    scale, rotation, translation = sim
    require(np.isfinite(scale) and scale > 0 and np.isfinite(translation).all()
            and np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-10, rtol=0)
            and abs(np.linalg.det(rotation)-1.) <= 1e-10, "Invalid similarity")
    candidate = pc.Sim3d(scale, pc.Rotation3d(rotation), translation)
    solver = SimpleNamespace(set_random_seed=pc.set_random_seed,
                             align_reconstructions_via_reprojections=lambda *args, **kwargs: candidate)
    primary, secondary = [pc.Reconstruction(str(root / RUN / "models" / i)) for i in ("0", "1")]
    _, _, result = gate.prealignment(np, solver, primary, secondary)
    result.pop("added_names")
    for row in result["shared"]:
        row.pop("name")
    return result


def analyze(root, mode, wheel=None):
    info, observations, primary, secondary = inventory(root)
    report = dict(phase="475A", mode=mode, inventory=info, image_reads=0, pose_transfers=0, status="PASS")
    if mode == "inventory":
        return report
    if mode == "landmarks":
        sim, diagnostics = fit_landmarks(primary, secondary)
        report["phase"] = "475B"
    elif mode == "cameras":
        sim, diagnostics = fit_cameras(observations)
        report["phase"] = "475C"
    else:
        raise ValueError("Unknown mode")
    result = score(root, wheel, sim)
    require([r["observations"] for r in result["shared"]] == info["per_camera"], "Camera order differs")
    passed = result["shared_passing"] >= gate.MIN_SHARED
    report.update(status="PASS" if passed else "REJECTED", alignment=result, diagnostics=diagnostics,
                  sim=dict(scale=sim[0], rotation=sim[1].tolist(), translation=sim[2].tolist()),
                  wheel_sha256=gate.original.WHEEL_SHA256)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--mode", required=True, choices=("inventory", "landmarks", "cameras"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--wheel", type=Path)
    args = parser.parse_args()
    if args.mode != "inventory" and not args.wheel:
        parser.error("Scoring requires the pinned PyCOLMAP wheel")
    with args.out.open("x") as stream:
        json.dump(analyze(args.root.resolve(strict=True), args.mode, args.wheel), stream, sort_keys=True, allow_nan=False)
        stream.write("\n")
    print(digest(args.out))

