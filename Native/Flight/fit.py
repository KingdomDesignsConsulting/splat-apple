"""Offline CPU fit of a private, training-only, viewer-specific Gaussian cloud."""
import os
for _key in ("VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_key] = "1"

import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import monotonic

import numpy as np
import scipy
from scipy.spatial import Delaunay, cKDTree

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "results/phase291-320"
INTEGRATION = ROOT / "Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration"
LIMIT = 350000
COUNT = 255
PINS = {
    "room": (
        (384, 256), "phase475f-refine-20261214-183743", "phase475g-pack-20261214-184244/packed",
        "42b7a6dfd03acc3b7ae3a85b466faddb71603890d577f45c795bdd4cdf7dc7c1",
        "4119dd67f6215531389dde08c15a3590e7fe11c443b0efc4dd2e456ad2768659",
        "87cea6b50491b91d48b55dd2864f58df38e55b92ffef6f5f57ba1c676248167c",
        "71aadad28706f22aae276098310f95fd29935c4330c34343cf2959f9ea316aa9"),
    "kitchen": (
        (640, 480), "phase329-kitchen-20261209-210225", "phase341-streamed-kitchen-20261209-163521",
        "058ee0ed729c53efb467ffa0e2eafc35dce89f208d0984edde3a9123c8718f53",
        "c9d71b21efdabba23609ab47ee602cf1817ee60dc73891070cbbdfd80cee0af2",
        "308b3295cf85a87cf87dcc3ea0dcb91eb30f6d7daf4b36971d5f5f04b5c95dd7",
        "c2ca40d134f8e5a2898aed916db19f4d5bee6b4dbbfe276039ef02aa7c301108"),
}


def check(value, message):
    if not value:
        raise ValueError(message)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


check(digest(INTEGRATION / "phase295_prepare_sh0.py") ==
      "26a05dec1f60363fe6720b7a1ef06eee52d500a73eab2f633590b3296ea29889", "Map reader changed")
sys.path.insert(0, str(INTEGRATION))
from phase295_prepare_sh0 import read_map, raster_intrinsics, unpack


def read_tracks(path, ids):
    """Use only the registered 3D IDs of observations, deduplicated by camera."""
    order = np.argsort(ids)
    table = {}
    with path.open("rb") as f:
        for _ in range(unpack(f, "Q")[0]):
            unpack(f, "i7di")
            name = bytearray()
            while True:
                c = f.read(1)
                check(c and len(name) < 4096, "Invalid camera name")
                if c == b"\0":
                    break
                name.extend(c)
            n, = unpack(f, "Q")
            xy = np.fromfile(f, dtype=[("xy", "<f8", 2), ("id", "<i8")], count=n)
            pids = np.unique(xy["id"])
            pids = pids[pids >= 0].astype(np.uint64)
            rows = order[np.searchsorted(ids[order], pids)]
            check(np.array_equal(ids[rows], pids), "Broken track")
            table[name.decode()] = rows
    return table


def load(scene, pixels):
    size, source, target, manifest, *pins = PINS[scene]
    maps = DATA / source / "sparse/0"
    store = DATA / target / "prepared"
    for name, pin in zip(("cameras.bin", "images.bin", "points3D.bin"), pins, strict=True):
        check(digest(maps / name) == pin, "Training map changed")
    check(digest(store / "manifest.json") == manifest, "Training store changed")
    record = json.loads((store / "manifest.json").read_bytes())
    geom = store / "geometry.npz"
    check(digest(geom) == record["geometry_sha256"], "Initialization changed")
    names, xyz, rgb, ids, _, single = read_map(maps)
    tracks = read_tracks(maps / "images.bin", ids)
    check(not single and len(names) == COUNT and set(names) == set(tracks), "Unverified tracks")
    cams = [names[n] for n in sorted(names)]
    centers = np.array([-r.T @ t for (r, t), _ in cams])
    center = centers.mean(0)
    radius = np.linalg.norm(centers - center, axis=1).max()
    xyz = ((xyz - center) / radius).astype("<f4")
    k = np.array([raster_intrinsics(intr, (w, h), size) for _, (intr, w, h) in cams])
    with np.load(geom, allow_pickle=False) as archive:
        w2c = archive["W2C"]
        derived = np.repeat(np.eye(4, dtype="<f4")[None], COUNT, axis=0)
        for m, ((r, t), _) in zip(derived, cams, strict=True):
            m[:3, :3] = r
            m[:3, 3] = (r @ center + t) / radius
        check(np.array_equal(derived, w2c) and np.array_equal(k, archive["intrinsics"]), "Camera mismatch")
        check(np.all(cKDTree(xyz).query(archive["means"])[0] == 0), "Initialization mismatch")
    axes = w2c[:, :3, :3]
    eyes = -np.einsum("nji,nj->ni", axes, w2c[:, :3, 3])
    poses = np.column_stack((axes.reshape(-1, 9), eyes, k))
    frames = None
    if pixels:
        w, h = size
        index = (store / "target-index.bin").read_bytes()
        check(len(index) == COUNT * 32 and sha256(index).hexdigest() == record["target_index_sha256"],
              "Bad training target index")
        frames = np.empty((COUNT, h, w, 3), np.uint8)
        for block in range(16):
            with (store / f"targets-{block:03d}.rgb").open("rb") as f:
                for i in range(block * 16, min(COUNT, block * 16 + 16)):
                    check(f.readinto(frames[i]) == frames[i].nbytes and
                          sha256(frames[i]).digest() == index[32*i:32*i+32], "Training target mismatch")
                check(not f.read(1), "Trailing target bytes")
    return xyz, rgb.astype(np.float32), poses, [tracks[n] for n in sorted(names)], frames


def project(p, pose):
    view = (p - pose[9:12]) @ pose[:9].reshape(3, 3).T
    z = view[:, 2]
    uv = view[:, :2] / np.maximum(z[:, None], .001) * pose[12:14] + pose[14:16]
    return uv, z


def sample(frame, uv):
    h, w = frame.shape[:2]
    xy = np.clip(uv, (0, 0), (w-1.0001, h-1.0001))
    x, y = xy.astype(int).T
    a, b = (xy - np.floor(xy)).T[:, :, None]
    return ((1-b) * ((1-a)*frame[y, x] + a*frame[y, x+1]) +
            b * ((1-a)*frame[y+1, x] + a*frame[y+1, x+1])).astype(np.float32)


def recolor(xyz, prior, poses, tracks, frames):
    """Robust RGB fit over each landmark's own registered training cameras."""
    h, w = frames.shape[1:3]
    rows, observed = [], []
    for camera, idx, frame in zip(poses, tracks, frames, strict=True):
        uv, z = project(xyz[idx], camera)
        ok = (z > .01) & ((uv >= -.5) & (uv < (w-.5, h-.5))).all(axis=1)
        rows.append(idx[ok])
        observed.append(sample(frame, uv[ok]))
    rgb, index = np.concatenate(observed), np.concatenate(rows)
    fitted = prior.copy()
    for _ in range(3):
        diff = rgb - fitted[index]
        weight = 1 / np.sqrt(1 + (diff * diff).mean(1) / 18**2)
        mass = np.bincount(index, weights=weight, minlength=len(xyz))
        sums = np.column_stack([np.bincount(index, weights=weight*c, minlength=len(xyz)) for c in rgb.T])
        fitted = ((sums + .5 * prior) / (mass[:, None] + .5)).astype(np.float32)
    return fitted, dict(samples=len(index), multiview=int((np.bincount(index) >= 2).sum()))


def depths(xyz, pose, idx, grid, stride):
    """Interpolate inverse depth inside local, low-depth-jump triangles only."""
    xy, z = project(xyz[idx], pose)
    keep = z > .04
    xy, z = xy[keep], z[keep]
    mesh = Delaunay(xy)
    corners = mesh.simplices
    depths = z[corners]
    extent = np.ptp(xy[corners], axis=1).max(1)
    valid = (extent < stride * 15) & (np.ptp(depths, axis=1) < depths.min(1)*.10)
    face = mesh.find_simplex(grid)
    good = np.flatnonzero((face >= 0) & valid[face])
    transform = mesh.transform[face[good]]
    w = np.einsum("nij,nj->ni", transform[:, :2], grid[good] - transform[:, 2])
    inv = np.column_stack((w, 1 - w.sum(1))) / depths[face[good]]
    out = np.zeros(len(grid), dtype=np.float32)
    out[good] = 1 / inv.sum(1)
    return out


def fill(xyz, poses, tracks, frames, limit):
    """Require agreement with two additional cameras in color, depth and parallax."""
    h, w = frames.shape[1:3]
    stride = 3 if w == 384 else 5
    y, x = np.mgrid[1:h:stride, 1:w:stride]
    grid = np.column_stack((x.ravel(), y.ravel()))
    zbuf = np.array([depths(xyz, p, idx, grid, stride).reshape(x.shape)
                     for p, idx in zip(poses, tracks, strict=True)])
    positions, colors = [], []
    eyes = poses[:, 9:12]
    for i, p in enumerate(poses):
        mask = zbuf[i].ravel() > 0
        uv, z = grid[mask], zbuf[i].ravel()[mask]
        rays = np.column_stack(((uv - p[14:16]) / p[12:14], np.ones(len(z))))
        pts = (rays * z[:, None]) @ p[:9].reshape(3, 3) + eyes[i]
        base = frames[i, uv[:, 1], uv[:, 0]].astype(np.float32)
        color = base.copy()
        count = np.ones(len(base), np.int32)
        shift = np.linalg.norm(eyes - eyes[i], axis=1)
        cost = shift + .8 * (1 - poses[:, 6:9] @ p[6:9])
        cost[shift < .02] = np.inf
        for j in np.argsort(cost)[:5]:
            if not np.isfinite(cost[j]):
                continue
            q, depth = project(pts, poses[j])
            gx, gy = np.rint((q - 1) / stride).astype(int).T
            inside = np.flatnonzero((depth > .04) & (gx >= 0) & (gy >= 0) &
                                    (gx < x.shape[1]) & (gy < x.shape[0]))
            other = zbuf[j, gy[inside], gx[inside]]
            k = inside[np.abs(other - depth[inside]) < .025 * depth[inside]]
            # Require a transverse baseline of at least 0.5% of the surface range.
            rays_k = pts[k] - eyes[i]
            transverse = np.linalg.norm(np.cross(rays_k, eyes[j] - eyes[i]), axis=1)
            k = k[transverse > .005 * (rays_k * rays_k).sum(1)]
            observed = sample(frames[j], q[k])
            accept = np.abs(observed - base[k]).mean(1) <= 14
            color[k[accept]] += observed[accept]
            count[k[accept]] += 1
        valid = count >= 3
        positions.append(pts[valid].astype("<f4"))
        colors.append((color[valid] / count[valid, None]).astype("<f4"))
    additions = np.concatenate(positions)
    check(len(additions) > 0, "No consistent triangulated proposals")
    # Prefer separated points in gaps. Keep at most one proposal per fine voxel.
    tree = cKDTree(xyz)
    distance = tree.query(additions, workers=2)[0]
    valid = np.flatnonzero((distance > .002) & (distance < .12))
    voxels = np.ascontiguousarray(np.floor(additions[valid] / .004), dtype="<i4")
    _, keep = np.unique(voxels.view("V12").ravel(), return_index=True)
    candidates = valid[keep]
    if len(candidates) > limit:
        weights = np.minimum(.025, distance[candidates])
        candidates = np.random.default_rng(20402).choice(candidates, limit, replace=False, p=weights/weights.sum())
    check(len(candidates) > 0, "No usable multi-view fill")
    return additions[candidates], np.concatenate(colors)[candidates], len(additions)


def cloud(xyz, colors):
    """Local covariance ellipsoids with a small thickness floor on flat surfaces."""
    tree = cKDTree(xyz)
    out = np.zeros((len(xyz), 16), "<f4")
    out[:, :3] = xyz
    out[:, 4:7] = np.clip(colors / 255, 0, 1)
    for start in range(0, len(xyz), 8192):
        section = slice(start, start + 8192)
        pts = xyz[section]
        distance, indices = tree.query(pts, 13, workers=2)
        local = xyz[indices[:, 1:]].astype(np.float64) - pts[:, None]
        scatter = np.swapaxes(local, 1, 2) @ local / 12
        values, axes = np.linalg.eigh(scatter)
        sigma = np.sqrt(np.maximum(values, 0))
        size = np.clip(.59 * distance[:, 5], .001, .043)
        sigma = size[:, None] * np.clip(sigma / np.maximum(sigma[:, 1:2], 1e-9), .18, 1.55)
        cov = (axes * (sigma * sigma)[:, None, :]) @ np.swapaxes(axes, 1, 2)
        out[section, 7] = np.clip(.85 * .06 / np.maximum(.06, distance[:, 5]), .14, .85)
        out[section, 8:11] = np.diagonal(cov, axis1=1, axis2=2)
        out[section, 12:15] = cov[:, (0, 0, 1), (1, 2, 2)]
    check(np.isfinite(out).all() and (out[:, 8:11] > 0).all(), "Invalid ellipsoids")
    return out


def write(path, data):
    with path.open("x") as f:
        json.dump(data, f, allow_nan=False, separators=(",", ":"))


def fit(scene, stage, output):
    start = monotonic()
    xyz, colors, poses, tracks, frames = load(scene, stage != "raw")
    initial = len(xyz)
    proof = dict(scene=scene, inputs=PINS[scene], sparse=initial, train_targets=0 if frames is None else COUNT,
                 raw_reads=0, dev_reads=0, final_reads=0)
    if stage != "raw":
        colors, proof["color"] = recolor(xyz, colors, poses, tracks, frames)
    if stage == "dense":
        extra, extra_rgb, proof["consistent_proposals"] = fill(xyz, poses, tracks, frames, LIMIT-initial)
        xyz = np.vstack((xyz, extra))
        colors = np.vstack((colors, extra_rgb))
    check(initial <= len(xyz) <= LIMIT, "Population outside contract")
    array = cloud(xyz, colors)
    w, h = PINS[scene][0]
    binary, cameras = output / (scene + ".bin"), output / (scene + ".json")
    with binary.open("xb") as f:
        array.tofile(f)
    write(cameras, dict(width=w, height=h, poses=poses.tolist()))
    proof.update(rows=len(xyz), seconds=monotonic()-start, binary=digest(binary), cameras=digest(cameras))
    print(scene, len(xyz), proof["binary"], proof["seconds"], flush=True)
    return proof


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=("raw", "color", "dense"), default="dense")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    args.out.mkdir(mode=0o700)
    records = [fit(scene, args.stage, args.out) for scene in PINS]
    write(args.out / "report.json", dict(status="PASS", script=digest(Path(__file__)), stage=args.stage,
          numpy=np.__version__, scipy=scipy.__version__, scenes=records))
