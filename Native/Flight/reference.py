"""Independent CPU oracle. No MLX, held-out images or GPU.

--fixture NEW_DIRECTORY --out NEW_JSON writes synthetic.bin, expected.bgra and CPU tests.
--verify RAW_BGRA --pin SHA256 --out NEW_JSON compares the same synthetic scene.
--score room|kitchen --case 0|2 --input RAW_BGRA --pin SHA256 --out NEW_JSON
scores a native 640x360 training camera against a bilinear center crop of its
authenticated target. Also scores the corresponding old PNG on the same grid.
"""
import argparse
from io import BytesIO
import json
import os
from pathlib import Path

import numpy as np
from PIL import Image
from diagnose import (CATALOG, INPUTS, RESULTS, check, digest, metrics, preview, streamed)

OLD = "db3b44f6224a5c49fc2333e5f3b43dbe4214d9cef0444fb2f059129624725b3a"
NEW_ROOM = "e5c8894e272804da0531219c6552864f1d880bf59900cb9ff5ac56f5fbf2bab5"
LENS = np.array([40., 40., 31.5, 17.5])
SIZE = (64, 36)
LIMIT = 48_000_000


def fixture():
    # xyz, RGB, alpha, diagonal, xy/xz/yz. The nearer red is listed first.
    rows = [
        (0, 0, 1, 1, 0, 0, .72, .006, .009, .004, .003, 0, 0),
        (0, 0, 2, 0, 0, 1, .88, .055, .02, .003, -.009, 0, 0),
        (-.5, -.2, 1, 0, 1, 0, .66, .004, .012, .002, -.004, .001, 0),
        (-.5, -.2, 1, 1, 0, 1, .65, .01, .003, .001, .002, 0, .0003),
        (.82, .2, 1, .1, .8, 1, .94, .02, .018, .01, .009, .002, -.002),
        (0, 0, -1, 1, 1, 1, 1, .01, .01, .01, 0, 0, 0),
        (0, 0, .01, 1, 1, 1, 1, .01, .01, .01, 0, 0, 0),
        (0, 0, 1, 1, 1, 1, .001, .01, .01, .01, 0, 0, 0),
        (.4, -.2, 1, 1, .7, .1, 1, .009, .021, .002, .011, 0, 0)]
    data = np.zeros((len(rows), 16), dtype="<f4")
    data[:, [0,1,2,4,5,6,7,8,9,10,12,13,14]] = rows
    return data


def perspective(xyz, lens):
    return lens[:2]*xyz[:2]/xyz[2]+lens[2:]


def project(row, lens=LENS):
    """Camera coordinates, identity extrinsic for this diagnostic scene."""
    xyz = row[:3]
    mean = perspective(xyz, lens)
    jac = np.diag(lens[:2]/xyz[2]) @ np.column_stack((np.eye(2), -xyz[:2]/xyz[2]))
    cov = np.diag(row[8:11])
    cov[np.triu_indices(3, 1)] = row[12:15]
    cov[np.tril_indices(3, -1)] = row[12:15]
    check(np.linalg.eigvalsh(cov).min() > 0, "Invalid covariance")
    return mean, jac, cov, jac @ cov @ jac.T + .3*np.eye(2)


def render(rows):
    """Float64 full-screen inverse covariance. Round normalized color after each layer."""
    width, height = SIZE
    grid = np.indices((height, width))[::-1].transpose(1, 2, 0)
    img = np.zeros_like(grid[:, :, :1], dtype=np.float64).repeat(3, axis=2)
    indices = []
    for i in np.argsort(-rows[:, 2], kind="stable"):
        row = rows[i].astype(float)
        if row[2] <= .01 or row[7] < 1/255:
            continue
        mean, _, _, cov = project(row)
        extents = np.minimum(3.33*np.sqrt(cov.diagonal()), 128.)
        if np.any(mean+extents < 0) or np.any(mean-extents > np.array(SIZE)-1):
            continue
        indices.append(int(i))
        d = grid-mean
        d2 = np.einsum("...i,ij,...j->...", d, np.linalg.inv(cov), d)
        alpha = np.minimum(.99, row[7]*np.exp(-.5*d2))
        alpha[(d2 > 3.33**2) | (alpha < 1/255) | (np.abs(d) > extents).any(2)] = 0
        img = np.rint(img*(1-alpha[:, :, None])+255*row[4:7]*alpha[:, :, None])
    return img.astype(np.uint8), indices


def tests(rows):
    img, order = render(rows)
    check(order == [1, 0, 2, 3, 4, 8], "Near plane, opacity or stable order")
    check(img[18, 32, 0] > img[18, 32, 2] > 0, "Near red did not occlude blue")
    check(np.array_equal(render(rows[[1, 0]])[0], render(rows[:2])[0]), "Physical depth order")
    check(not np.array_equal(render(rows[[2, 3]])[0], render(rows[[3, 2]])[0]), "Depth tie order")
    check(not render(rows[5:8])[0].any(), "Excluded row contributed")
    check(img[:, -1].any() and not img[0, -1].any(), "Offscreen clipping")
    row = rows[4].astype(float)
    mean, jac, cov, projected = project(row)
    eps = 1e-5
    numerical = np.column_stack([(perspective(row[:3]+axis, LENS)-perspective(row[:3]-axis, LENS))/(2*eps)
                                 for axis in np.eye(3)*eps])
    check(np.allclose(numerical, jac, atol=1e-7, rtol=0), "Perspective Jacobian")
    check(np.allclose(numerical @ cov @ numerical.T+.3*np.eye(2), projected, atol=1e-7, rtol=0),
          "Perspective covariance")
    # Smooth single sample. Evaluate derivatives away from saturation, support and quantization.
    delta = np.array([1.75, -2.])
    def rgb(x):
        inv = np.linalg.inv(project(x)[3])
        return x[4:7]*x[7]*np.exp(-.5*delta@inv@delta)
    q = jac.T @ np.linalg.solve(projected, delta)
    errors = []
    for k in (4, 5, 6, 7, 8, 9, 10, 12, 13, 14):
        offset = np.eye(16)[k]*1e-7
        observed = (rgb(row+offset)-rgb(row-offset))/2e-7
        if k <= 6:
            exact = np.eye(3)[k-4]*rgb(row)[k-4]/row[k]
        elif k == 7:
            exact = rgb(row)/row[k]
        elif k <= 10:
            exact = rgb(row)*.5*q[k-8]**2
        else:
            i, j = ((0, 1), (0, 2), (1, 2))[k-12]
            exact = rgb(row)*q[i]*q[j]
        errors.append(float(np.max(np.abs(observed-exact))))
    check(max(errors) < 1e-6, "Color, opacity or covariance derivative")
    return dict(order=order, max_derivative_error=max(errors),
                max_jacobian_error=float(np.max(np.abs(numerical-jac))))


def bgra(rgb):
    out = np.full((*rgb.shape[:2], 4), 255, np.uint8)
    out[:, :, :3] = rgb[:, :, ::-1]
    return out.tobytes()


def decode(path, pin, size):
    width, height = size
    data = preview.read_verified(path, pin, 4*width*height)
    pixels = np.frombuffer(data, np.uint8).reshape(height, width, 4)
    check((pixels[:, :, 3] == 255).all(), "Nonopaque BGRA")
    return pixels[:, :, 2::-1]


def crop(rgb):
    """Separable bilinear center sampling, clamped at sensor edge, no intermediate rounding."""
    h, w, _ = rgb.shape
    scale = 640/w
    out = rgb.astype(float)
    for axis, n, center in ((1, 640, w/2), (0, 360, h/2)):
        src = np.clip((np.arange(n)+.5-n/2)/scale+center-.5, 0, out.shape[axis]-1)
        i = np.floor(src).astype(int)
        t = (src-i).reshape((n, 1, 1) if axis == 0 else (1, n, 1))
        out = (1-t)*out.take(i, axis=axis)+t*out.take(np.minimum(i+1, out.shape[axis]-1), axis=axis)
    return out


def score(scene, case, rgb, library):
    proof = json.loads(preview.read_verified(RESULTS/"phase501-diagnostic-20261214-200444.json", OLD, 1 << 20))
    ref, = [x for x in proof["rows"] if x["scene"] == scene and x["index"] == case]
    folder, pin, storage, slots = INPUTS[scene]
    view = slots[case//2]
    if scene == "room":
        folder = storage = "phase475g-pack-20261214-184244/packed"
        pin = NEW_ROOM
    with streamed.open_prepared(RESULTS/folder/"descriptor.json", pin, RESULTS/storage/"prepared") as (spec, data):
        check(all(x["role"] == "train" for x in spec["views"]), "Nontraining input")
        targets = data["targets"]
        same = [i for i in range(targets.count) if targets.hashes[32*i:32*i+32].hex() == ref["target_sha256"]]
        check(same == [view] and spec["views"][view]["id"] == ref["camera"], "Ambiguous training crosswalk")
        target = targets[view]
        intrinsics = data["intrinsics"][view].tolist()
    preview.read_verified(library/"catalog.json", CATALOG, 16384)
    blob = preview.read_verified(library/f"{scene}-{case}.png", ref["png"], 8 << 20)
    with Image.open(BytesIO(blob), formats=("PNG",)) as image:
        check(image.mode == "RGB" and digest(image.tobytes()) == ref["rgb"], "Historical pixels")
        old = np.asarray(image)
    h, w, _ = target.shape
    fx, fy, cx, cy = intrinsics
    s = 640/w
    lens = [fx*s, fy*s, (cx+.5)*s-.5, (cy+.5-h/2)*s+179.5]
    center = crop(target)
    return dict(scene=scene, case=case, view=view, old_receipt=OLD, descriptor=pin,
                target=ref["target_sha256"], png=ref["png"], size=[640,360], lens=lens,
                filter="bilinear pixel centers, clamp-to-edge, no intermediate rounding",
                old=metrics(crop(old), center), new=metrics(rgb, center))


def run(args):
    if args.score:
        check(args.case is not None and args.library and args.input, "Score needs case, library and input")
        return score(args.score, args.case, decode(args.input, args.pin, (640,360)), args.library)
    rows = fixture()
    report = tests(rows)
    img, _ = render(rows)
    report.update(synthetic=digest(rows.tobytes()), expected=digest(bgra(img)), size=SIZE, lens=LENS.tolist())
    if args.fixture:
        args.fixture.mkdir(mode=0o700)
        for path, blob in (("synthetic.bin", rows.tobytes()), ("expected.bgra", bgra(img))):
            with (args.fixture/path).open("xb") as out:
                out.write(blob)
    else:
        err = np.abs(decode(args.verify, args.pin, SIZE).astype(float)-img)
        report.update(max_error=float(err.max()), mae_8bit=float(err.mean()))
        report["pass_pixels"] = bool(err.max() <= 2 and err.mean() <= .25)
    return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    action = cli.add_mutually_exclusive_group(required=True)
    action.add_argument("--fixture", type=Path)
    action.add_argument("--verify", type=Path)
    action.add_argument("--score", choices=tuple(INPUTS))
    cli.add_argument("--case", type=int, choices=(0, 2))
    cli.add_argument("--library", type=Path)
    cli.add_argument("--input", type=Path)
    cli.add_argument("--pin")
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    os.umask(0o077)
    check(not os.path.lexists(args.out), "Fresh output required")
    result = run(args)
    check("mlx.core" not in __import__("sys").modules, "Unexpected GPU import")
    result.update(status="PASS" if result.get("pass_pixels", True) else "FAIL",
                  source=digest(Path(__file__).read_bytes()), diagnose=digest(Path(__file__).with_name("diagnose.py").read_bytes()),
                  input_sha256=args.pin)
    with args.out.open("x") as out:
        out.write(json.dumps(result, sort_keys=True, indent=2, allow_nan=False)+"\n")
    raise SystemExit(0 if result["status"] == "PASS" else 1)
