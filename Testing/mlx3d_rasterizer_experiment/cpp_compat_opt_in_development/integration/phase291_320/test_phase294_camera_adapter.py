"""Independent CPU camera contract for the opt-in Bonsai SH0 input adapter."""
import argparse
import hashlib
import importlib.util
import json
import struct
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image


# Independent analytic cyclic permutation: camera (x,y,z) = world (z,x,y).
R = np.array([[0., 0., 1.], [1., 0., 0.], [0., 1., 0.]])
Q = [.5, .5, .5, .5]
WIDTH, HEIGHT = 319, 239
SIZE = [256, 192]
K = np.array([211., 230., 131.75, 122.25])
CENTERS = np.array([[-.25, 0., 0.], [.25, 0., 0.], [0., -.1, .1]])
POSES = [R, np.eye(3), R.T]
T = [-r @ c for r, c in zip(POSES, CENTERS)]
PIXEL_GATE = 3e-5
RAMP_GATE = .025


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def cameras(path, model):
    pars = K.tolist() if model == 1 else [211., 131.75, 122.25, .11]
    path.write_bytes(struct.pack("<QiiQQ4d", 1, 7, model, WIDTH, HEIGHT, *pars))


def fixture(root):
    sparse = root / "sparse"
    sparse.mkdir()
    cameras(sparse / "cameras.bin", 1)
    rng = np.random.default_rng(18)
    # Positive depth in all three cyclic camera orientations.
    points = [2.05, 2.02, 2.] + rng.uniform(-.03, .03, (4096, 3))
    # Offset the camera orientation so every point is in front and in frame.
    for v, r in enumerate(POSES):
        T[v] = np.array([-.88, -.94, .4]) - r @ CENTERS[v]
    rows = []
    for i, (q, t) in enumerate(zip([Q, [1., 0., 0., 0.], [.5, -.5, -.5, -.5]], T)):
        image = root / f"view{i}.png"
        Image.new("RGB", (WIDTH, HEIGHT), (10+i, 12, 20)).save(image)
        rows.append(dict(name=image.name, qvec=q, tvec=t.tolist(), image_size=[WIDTH, HEIGHT],
                         intrinsics=K.tolist(), sha256=digest(image), role="train" if i < 2 else "dev"))
    rows.append(dict(name="unread-final.png", role="final"))
    with (sparse / "images.bin").open("wb") as f:
        f.write(struct.pack("<Q", 2))
        for i, row in enumerate(rows[:2]):
            f.write(struct.pack("<i7di", i+1, *row["qvec"], *row["tvec"], 7))
            f.write(row["name"].encode() + b"\x00" + struct.pack("<Q", len(points)))
            camera_points = points @ POSES[i].T + T[i]
            for j, p in enumerate(camera_points):
                raw = p[:2] / p[2] * K[:2] + K[2:]
                f.write(struct.pack("<2dq", *raw, j+100))
    with (sparse / "points3D.bin").open("wb") as f:
        f.write(struct.pack("<Q", len(points)))
        for j, p in enumerate(points):
            f.write(struct.pack("<Q3d3BdQ4i", j+100, *p, 10, 11, 12, 0., 2, 1, j, 2, j))
    protocol = dict(protocol_version=1, views=rows, map_sha256={p.name:digest(p) for p in sparse.iterdir()},
                    settings=dict(size=SIZE,seeds=[20402,20403,20404],sampler="cycle training records in filename order",
                                  objective_reference="2aed0f9d5977ec06f3000fa606b9ffd6970b0906"))
    return sparse, protocol, points


def ramp_error():
    scale = np.array(SIZE) / [WIDTH, HEIGHT]
    worst = 0.
    for axis, ramp in enumerate(np.indices((HEIGHT, WIDTH), dtype=np.float32)[::-1]):
        im = Image.fromarray(ramp)
        out = np.asarray(im.resize(tuple(SIZE), Image.Resampling.LANCZOS))
        # Source samples encode their integer index. Map values through corner-origin coordinates.
        indices = np.indices(out.shape)[1-axis]
        error = (out + .5) * scale[axis] - .5 - indices
        worst = max(worst, float(np.abs(error[5:-5, 5:-5]).max()))
    return worst


def check(adapter):
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        sparse, protocol, points = fixture(root)
        args = SimpleNamespace(sparse=sparse, images=root, protocol=root/"protocol.json", seed=20402)
        args.protocol.write_text(json.dumps(protocol))
        out = root / "bundle"
        out.mkdir()
        adapter.prepare(args, out)
        scale = np.array(SIZE) / [WIDTH, HEIGHT]
        centers = [-r.T @ t for r,t in zip(POSES[:2], T[:2])]
        center = np.mean(centers, axis=0)
        radius = np.max(np.linalg.norm(centers - center, axis=1))
        worst = 0.
        with np.load(out / "initial_state.npz", allow_pickle=False) as bundle:
            ids = bundle["landmark_ids"].astype(np.int64) - 100
            if len(np.unique(ids)) != 4096:
                raise ValueError("Expected complete synthetic cloud")
            x = points[ids]
            np.testing.assert_allclose(bundle["means"], (x-center)/radius, rtol=0, atol=2e-7)
            for i, (pose, intr) in enumerate(zip(bundle["W2C"], bundle["intrinsics"])):
                world = x @ POSES[i].T + T[i]
                camera = bundle["means"].astype(np.float64) @ pose[:3,:3].T + pose[:3,3]
                np.testing.assert_allclose(camera, world/radius, atol=5e-7, rtol=0)
                index = camera[:,:2] / camera[:,2,None] * intr[:2] + intr[2:]
                # Corner-origin COLMAP -> resized corner-origin -> raster center index.
                expected = (world[:,:2] / world[:,2,None] * K[:2] + K[2:])*scale - .5
                worst = max(worst, float(np.max(np.abs(index-expected))))
        if worst > PIXEL_GATE:
            raise ValueError(f"Adapter projection max-axis error {worst} > {PIXEL_GATE} px")
        # A realistic SIMPLE_RADIAL off-axis ray has a measurable displacement.
        # The Bonsai-specific adapter must refuse it until distortion is handled.
        ray = np.array([.42, -.36])
        delta = float(np.linalg.norm(211. * .11 * (ray @ ray) * ray * scale))
        cameras(sparse / "cameras.bin", 2)
        protocol["map_sha256"]["cameras.bin"] = digest(sparse / "cameras.bin")
        args.protocol.write_text(json.dumps(protocol))
        try:
            adapter.prepare(args, out)
        except ValueError as exc:
            if "PINHOLE" not in str(exc):
                raise
        else:
            raise ValueError("Unsupported distortion silently accepted")
        error = ramp_error()
        if error > RAMP_GATE:
            raise ValueError(f"Lanczos affine ramp max-axis error {error} > {RAMP_GATE} px")
        return dict(max_projection_axis_error_px=worst,gate_px=PIXEL_GATE,sample_points=4096,
                    tested_poses=3,pillow_ramp_max_axis_error_px=error,pillow_ramp_gate_px=RAMP_GATE,
                    unsupported_radial_rejected=True,offaxis_radial_displacement_px=delta)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("adapter", type=Path)
    args = parser.parse_args()
    spec = importlib.util.spec_from_file_location("phase295_adapter",args.adapter)
    adapter = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(adapter)
    print(json.dumps(check(adapter), sort_keys=True))
