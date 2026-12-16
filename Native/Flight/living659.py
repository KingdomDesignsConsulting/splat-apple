"""Build a bounded Living Room splat from authenticated training photos and a PINHOLE map."""
import argparse
import json
import os
from pathlib import Path
import re
import resource
import signal
import subprocess
import time

import fit
import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

WIDTH, HEIGHT = 384, 216
MAX_POINTS = 180_000
SOURCES = {
    "fit.py": "7a4280f54bbcf5ec0760a1a0c0fa757130516397cb5c2a2316a3f9a22e97c3f0",
    "learn.cpp": "216474e8cc7cdb65a5ab364c92c3adeb5d05a1fe0ed9a61a6a7398779c0652e5",
}
ROOT = Path(__file__).resolve().parent
PHOTO = re.compile(r"LivingRoom_[0-9]{4}\.jpg")


def verified(path, expected):
    fit.check(path.is_file() and not path.is_symlink() and fit.digest(path) == expected,
              f"Unexpected file identity: {path.name}")


def write_binary(path, rows):
    with path.open("xb") as stream:
        rows.tofile(stream)


def export_ply(path, rows):
    covariance = np.zeros((len(rows), 3, 3))
    covariance[:, range(3), range(3)] = rows[:, 8:11]
    covariance[:, (0, 0, 1), (1, 2, 2)] = rows[:, 12:15]
    covariance[:, (1, 2, 2), (0, 0, 1)] = rows[:, 12:15]
    values, axes = np.linalg.eigh(covariance)
    fit.check(np.all(values > 0), "Invalid covariance")
    axes[:, :, 0] *= np.sign(np.linalg.det(axes))[:, None]
    rotation = Rotation.from_matrix(axes).as_quat()[:, [3, 0, 1, 2]]
    opacity = np.clip(rows[:, 7], 1e-5, 1 - 1e-5)
    color = (rows[:, 4:7] - .5) / .28209479177387814
    ply = np.column_stack((rows[:, :3], np.zeros((len(rows), 3)), color, np.log(opacity / (1 - opacity)),
                          .5 * np.log(values), rotation)).astype("<f4")
    fields = ("x", "y", "z", "nx", "ny", "nz", "f_dc_0", "f_dc_1", "f_dc_2",
              "opacity", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3")
    header = ["ply", "format binary_little_endian 1.0", f"element vertex {len(ply)}",
              *[f"property float {name}" for name in fields], "end_header"]
    with path.open("xb") as stream:
        stream.write(("\n".join(header) + "\n").encode())
        ply.tofile(stream)


def load(args):
    verified(args.photos_manifest, args.photos_pin)
    photos = json.loads(args.photos_manifest.read_bytes())["photos"]
    for name, expected in zip(("cameras.bin", "images.bin", "points3D.bin"), args.map_pins, strict=True):
        verified(args.sparse / name, expected)
    cameras, xyz, colors, ids, repeated, single = fit.read_map(args.sparse)
    tracks = fit.read_tracks(args.sparse / "images.bin", ids)
    fit.check(len(cameras) >= 30 and len(xyz) >= 500 and single == 0,
              "Insufficient registered camera support")
    fit.check(len(xyz) < MAX_POINTS and set(cameras) <= photos.keys(), "Unexpected training population")
    names = sorted(cameras)
    picked = [name for name in names if len(tracks[name]) >= 30]
    fit.check(len(picked) >= 30, "Insufficient well-supported training cameras")
    rotations = np.array([cameras[name][0][0] for name in picked])
    centers = np.array([-r.T @ cameras[name][0][1] for r, name in zip(rotations, picked, strict=True)])
    center = centers.mean(0)
    radius = float(np.linalg.norm(centers - center, axis=1).max())
    fit.check(np.isfinite(radius) and radius > 1e-8, "Degenerate camera path")
    world = ((xyz - center) / radius).astype("<f4")
    fit.check(np.max(np.abs(world)) < 1000, "Excessive sparse-map extent")
    eyes = (centers - center) / radius
    intrinsics = []
    frames = []
    for name in picked:
        fit.check(PHOTO.fullmatch(name), "Non-training image name")
        path = args.photos / name
        verified(path, photos[name]["sha256"])
        lens, w, h = cameras[name][1]
        intrinsics.append(fit.raster_intrinsics(lens, (w, h), (WIDTH, HEIGHT)))
        with Image.open(path) as photo:
            frames.append(np.asarray(photo.convert("RGB").resize((WIDTH, HEIGHT), Image.Resampling.LANCZOS)))
    poses = np.column_stack((rotations.reshape(-1, 9), eyes, intrinsics)).astype("<f4")
    return world, colors, poses, [tracks[name] for name in picked], np.stack(frames), picked, center, radius, repeated


def refine(exe, parent, poses, frames, folder):
    cameras = np.random.default_rng(20402).permutation(len(frames))
    session = folder / "train.dat"
    with session.open("xb") as buffer:
        np.array([len(parent), WIDTH, HEIGHT, len(cameras), 5], "<i4").tofile(buffer)
        parent.tofile(buffer)
        for index in cameras:
            poses[index].tofile(buffer)
            (frames[index].astype("<f4") / np.float32(255)).tofile(buffer)
    dest = folder / "living-room.bin"
    with session.open("rb") as data, dest.open("xb") as output:
        subprocess.run([exe], stdin=data, stdout=output, timeout=360, check=True)
    rows = np.fromfile(dest, dtype="<f4").reshape(-1, 16)
    fit.check(rows.shape == parent.shape and np.array_equal(rows[:, :4], parent[:, :4]) and
              np.isfinite(rows).all() and np.all((rows[:, 4:8] >= 0) & (rows[:, 4:8] <= 1)),
              "Learned color or covariance result out of scope")
    return rows


def main(args):
    start = time.monotonic()
    os.umask(0o077)
    signal.alarm(520)
    args.out.mkdir(mode=0o700)
    for name, pin in SOURCES.items():
        verified(ROOT / name, pin)
    world, colors, poses, tracks, frames, names, center, radius, repeated = load(args)
    colors, fitted = fit.recolor(world, colors, poses, tracks, frames)
    extra, extra_rgb, proposals = fit.fill(world, poses, tracks, frames, MAX_POINTS - len(world))
    rows = fit.cloud(np.vstack((world, extra)), np.vstack((colors, extra_rgb)))
    fit.check(len(rows) <= MAX_POINTS and len(extra) > 0, "Invalid dense seed population")
    seed = args.out / "seed.bin"
    write_binary(seed, rows)
    camera_path = args.out / "cameras.json"
    normalization = dict(center=center.tolist(), radius=radius, width=WIDTH, height=HEIGHT,
                         poses=poses.tolist(), names=names, original_map=args.map_pins)
    fit.write(camera_path, normalization)
    fit.write(args.out / "seed.json", dict(status="PASS", points=len(rows), sparse=len(world),
              photos=len(frames), seed=fit.digest(seed), cameras=fit.digest(camera_path)))
    print(f"Seed ready: {len(rows)} splats, {len(frames)} training poses", flush=True)
    exe = args.out / "learn"
    subprocess.run(["/usr/bin/clang++", "-std=c++17", "-O3", "-ffp-contract=off", ROOT / "learn.cpp",
                    "-o", exe], timeout=60, check=True)
    learned = refine(exe, rows, poses, frames, args.out)
    ply = args.out / "living-room.ply"
    export_ply(ply, learned)
    report = dict(status="PASS", scope="One CPU appearance-fit pass, train photos only",
                  sparse=len(world), points=len(learned), poses=len(poses), photos=args.photos_pin,
                  prepared_reads=len(frames), flythrough_reads=0, source=fit.digest(Path(__file__)),
                  map=args.map_pins, output=fit.digest(args.out / "living-room.bin"), ply=fit.digest(ply),
                  seed=fit.digest(seed), cameras=fit.digest(camera_path), proposals=proposals, color=fitted,
                  repeated_image_observations_deduplicated=repeated,
                  elapsed=time.monotonic() - start, peak_rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    fit.write(args.out / "report.json", report)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--sparse", type=Path, required=True)
    cli.add_argument("--map-pins", nargs=3, required=True)
    cli.add_argument("--photos", type=Path, required=True)
    cli.add_argument("--photos-manifest", type=Path, required=True)
    cli.add_argument("--photos-pin", required=True)
    cli.add_argument("--out", type=Path, required=True)
    main(cli.parse_args())
