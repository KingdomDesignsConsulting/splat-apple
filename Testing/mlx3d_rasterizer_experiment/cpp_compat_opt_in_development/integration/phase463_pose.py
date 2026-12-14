"""Training-only resection of the authenticated Room map, without pose seeds."""
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from phase295_prepare_sh0 import count, unpack, require
from prepare_phase358_room_reliability import inputs, COUNT


def estimate(xyz, xy, intrinsics):
    """Normalized calibrated DLT followed by robust pixel-domain refinement."""
    require(len(xyz) >= 6 and np.isfinite(xy).all(), "Insufficient pose evidence")
    center = xyz.mean(axis=0)
    radius = np.linalg.norm(xyz-center, axis=1).mean()
    require(radius > 0, "Collapsed map")
    points = (xyz-center) / radius
    homogeneous = np.column_stack((points, np.ones(len(points))))
    focal, principal = intrinsics[:2], intrinsics[2:]
    uv = (xy-principal)/focal
    a = np.zeros((len(points), 2, 12))
    a[:, 0, :4] = a[:, 1, 4:8] = homogeneous
    a[:, :, 8:] = -uv[:, :, None] * homogeneous[:, None, :]
    def seed(rows):
        _, singular, axes = np.linalg.svd(rows.reshape(-1, 12), full_matrices=False)
        require(singular[-2] > singular[0]*1e-9, "Degenerate pose")
        p = axes[-1].reshape(3, 4)
        p *= np.sign(np.linalg.det(p[:, :3]))
        u, s, vt = np.linalg.svd(p[:, :3])
        return np.r_[Rotation.from_matrix(u @ vt).as_rotvec(), p[:, 3]/s.mean()]

    def transform(x):
        return Rotation.from_rotvec(x[:3]).apply(points) + x[3:]

    def residual(x):
        camera = transform(x)
        return (camera[:, :2]/camera[:, 2:] * focal + principal - xy).ravel()

    # Select a stable starting pose using only the training observations.
    def score(x):
        if np.mean(transform(x)[:, 2] > 0) < .9:
            return np.inf
        return np.median(np.linalg.norm(residual(x).reshape(-1, 2), axis=1))

    start = seed(a)
    if score(start) > 3 and len(a) > 12:
        rng = np.random.default_rng(463)
        guesses = [seed(a[rng.choice(len(a), 12, replace=False)]) for _ in range(48)]
        start = min([start, *guesses], key=score)
    fit = least_squares(residual, start, loss="soft_l1", f_scale=2, x_scale="jac", max_nfev=400)
    if np.median(np.linalg.norm(fit.fun.reshape(-1, 2), axis=1)) > 3:
        fit = least_squares(residual, fit.x, loss="cauchy", f_scale=2, x_scale="jac", max_nfev=400)
    error = np.linalg.norm(fit.fun.reshape(-1, 2), axis=1)
    positive = float(np.mean(transform(fit.x)[:, 2] > 0))
    median = float(np.median(error))
    require(fit.success and positive >= .9 and median <= 3, "Unreliable pose")
    rotation = Rotation.from_rotvec(fit.x[:3])
    return rotation, fit.x[3:]*radius - rotation.apply(center), median, positive


def verify_poses(map_run):
    _, _, model, points, _, ids, names, _ = inputs(map_run)
    index = {int(k): i for i, k in enumerate(ids)}
    metrics = {}
    with (map_run/"sparse/0/images.bin").open("rb") as stream:
        require(count(stream, 8192) == COUNT, "Image count")
        for _ in range(COUNT):
            unpack(stream, "i7di")
            key = bytearray()
            while len(key) < 4096:
                c = stream.read(1)
                require(c, "Truncated name")
                if c == b"\0":
                    break
                key.extend(c)
            name = key.decode()
            require(name in model and name not in metrics, "Unexpected role")
            n = count(stream, 1000000)
            rows = np.fromfile(stream, [("xy","<f8",(2,)), ("pid","<i8")], count=n)
            require(len(rows) == n, "Truncated track")
            valid = rows[rows["pid"] >= 0]
            xyz = points[[index[int(i)] for i in valid["pid"]]]
            (r, t), (calibration, _, _) = model[name]
            recovered, translation, median, positive = estimate(xyz, valid["xy"], calibration)
            degrees = float(np.degrees((recovered * Rotation.from_matrix(r).inv()).magnitude()))
            require(degrees <= 1, "Pose orientation mismatch")
            delta = np.linalg.norm(recovered.inv().apply(translation) - r.T @ t)
            metrics[name] = (degrees, median, positive, float(delta), len(valid))
        require(not stream.read(1) and sorted(metrics) == names, "Pose coverage mismatch")
    angles, errors, depths, shifts, tracks = zip(*metrics.values())
    return dict(status="PASS", cameras=len(metrics), observations=sum(tracks), min_tracks=min(tracks),
                below_twelve=sum(n < 12 for n in tracks),
                max_angle_deg=max(angles), max_median_px=max(errors),
                min_positive=min(depths), max_center_delta_map_units=max(shifts))
