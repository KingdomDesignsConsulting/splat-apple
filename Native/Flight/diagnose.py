"""Phase 501. Diagnostic only, using four native training targets and the frozen viewer library."""
import argparse
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import sys

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results/phase291-320"
sys.path.insert(0, str(ROOT))
from mlx_gs import prepared_train as prepared, prepared_train_streamed as streamed, preview_checkpoint as preview
from mlx_gs.training.gradient_reference import project

CATALOG = "d970e9b6901f52b304ff9111da4bfe08513f22f702fb80d278a57631d1d30c10"
SOURCES = ["core/gaussians", "renderer/projection", "renderer/rasterizer", "renderer/projected_metal",
           "training/differentiable", "training/gradient_reference", "training/bounded_tiles_keyfix",
           "training/losses", "training/practical_checkpoint", "prepared_train", "prepared_train_streamed",
           "preview_checkpoint"]
INPUTS = {
    "room": ("phase380-fresh-directional-room-20261209-181200",
             "5fb3d5fe6590a05533ca34b37360b30af90a6a83ab025338a200486955348633",
             "phase380-fresh-directional-room-20261209-181200", (138, 168)),
    "kitchen": ("phase376-directional-full-budget-fixture-20261209-180126",
                "64eb50a790001b7ff89a0938ddbe3540e332ec8bd60b341538b8d70c7bb30b49",
                "phase341-streamed-kitchen-20261209-163521", (90, 49))
}


def check(test, message):
    if not test:
        raise ValueError(message)


def digest(blob):
    return sha256(blob).hexdigest()


def quantiles(a):
    check(np.isfinite(a).all(), "Nonfinite distribution")
    return dict(zip(("min", "p10", "p50", "p90", "p95", "p99", "max"),
                    np.percentile(a, [0, 10, 50, 90, 95, 99, 100]).tolist()))


def seams(rgb):
    """Mean absolute adjacent-channel difference in 8-bit units. Right/lower coordinate defines phase."""
    result = {}
    combined = np.zeros(4)
    for axis, name in enumerate(("y", "x")):
        delta = np.abs(np.diff(rgb, axis=axis)).swapaxes(0, axis)
        boundary = np.arange(1, len(delta)+1) % 16 == 0
        inside, edge = delta[~boundary], delta[boundary]
        result[name] = dict(boundary=float(edge.mean()), interior=float(inside.mean()),
                            ratio=float(edge.mean()/inside.mean()),
                            by_phase=[float(delta[(k-1) % 16::16].mean()) for k in range(16)])
        combined += (edge.sum(), edge.size, inside.sum(), inside.size)
    a, n, b, m = combined.tolist()
    return dict(**result, boundary=a/n, interior=b/m, ratio=(a/n)/(b/m))


def similarity(x, y):
    # Float64, separable 11x11 Gaussian with zero padding as in training/losses.py.
    weights = np.exp(-np.arange(-5, 6)**2 / 4.5)
    weights /= weights.sum()

    def smooth(a):
        for dim in (0, 1):
            a = a.swapaxes(0, dim)
            p = np.pad(a, ((5, 5), (0, 0), (0, 0)))
            a = sum(w*p[k:k+len(a)] for k, w in enumerate(weights)).swapaxes(0, dim)
        return a
    u, v = smooth(x), smooth(y)
    return float((((2*u*v+.0001)/(u*u+v*v+.0001)) *
                  ((2*(smooth(x*y)-u*v)+.0009)/(smooth(x*x)+smooth(y*y)-u*u-v*v+.0009))).mean())


def metrics(png, target):
    a, b = png.astype(np.float64), target.astype(np.float64)
    e = (a-b)/255
    mse = float(np.mean(e*e))
    return dict(mae=float(np.abs(e).mean()), mse=mse, rmse=mse**.5, psnr=float(-10*np.log10(max(mse, 1e-10))),
                ssim=similarity(a/255, b/255), png=seams(a), target=seams(b), residual=seams(a-b))


def projection(values, camera):
    """Witness actual pixel centers omitted by clipped 3-sigma boxes. No visibility through occluders implied."""
    pose = np.asarray(camera["w2c"])
    size = np.asarray(camera["size"])
    xy, conic, opacity, _ = project(values, pose, camera["intrinsics"])
    valid = (values[0] @ pose[:3, :3].T + pose[:3, 3])[:, 2] > .01
    sigma = np.sqrt(np.linalg.eigvalsh(np.linalg.inv(conic))[:, -1])
    raw = np.ceil(3*sigma)
    radius = np.minimum(raw, 1000)[:, None]
    lo = np.clip(np.floor((xy-radius)/16), 0, (size-1)//16)
    hi = np.clip(np.floor((xy+radius)/16), 0, (size-1)//16)
    total = int(np.prod(hi-lo+1, axis=1)[valid].sum())
    # On each first discarded row or column choose the nearest integer to
    # the conditional Gaussian maximum. This yields a conservative witness count.
    best = np.zeros(len(xy))
    for axis in (0, 1):
        other = 1-axis
        for edge in (16*lo[:, axis]-1, 16*(hi[:, axis]+1)):
            inside = valid & (edge >= 0) & (edge < size[axis])
            d = np.empty_like(xy)
            d[:, axis] = edge-xy[:, axis]
            opt = xy[:, other]-d[:, axis]*conic[:, axis, other]/conic[:, other, other]
            d[:, other] = np.clip(np.rint(opt), 0, size[other]-1)-xy[:, other]
            power = -.5*np.einsum("ni,nij,nj->n", d, conic, d)
            alpha = -np.expm1(-np.exp(power)*opacity[:, 0])
            best = np.maximum(best, np.where(inside & (power <= 0), alpha, 0))
    missed = best >= 1/255
    return dict(positive_depth=int(valid.sum()), interactions_float64=total, sigma_major_px=quantiles(sigma[valid]),
                radius_unclamped=quantiles(raw[valid]), clamped=int((valid & (raw > 1000)).sum()),
                omitted_support=int(missed.sum()), omitted_clamped=int((missed & (raw > 1000)).sum()),
                max_omitted_alpha=float(best.max()), strongest_index=int(best.argmax()) if best.any() else None)


def diagnose(library):
    catalog = json.loads(preview.read_verified(library/"catalog.json", CATALOG, 16384))
    models, rows = {}, []
    for scene, (folder, pin, storage, views) in INPUTS.items():
        with streamed.open_prepared(RESULTS/folder/"descriptor.json", pin, RESULTS/storage/"prepared") as pair:
            spec, data = pair
            check(all(view["role"] == "train" for view in spec["views"]), "Nontraining descriptor")
            identity = prepared.training_identity(spec, pin)
            path = library/f"{scene}.splat"
            model_pin = next(r["checkpoint"] for r in catalog if r["scene"] == scene)
            preview.read_verified(path, model_pin, preview.CHECKPOINT_LIMIT)
            header, arrays = preview.codec.load(path, identity)
            values = [arrays["parameter_"+k].astype(np.float64) for k in preview.codec.FIELDS]
            scales = np.exp(values[1])
            models[scene] = dict(rows=len(scales), step=header["steps"], checkpoint=model_pin,
                                 descriptor=pin, manifest=spec["prepared_sha256"],
                                 scales=quantiles(scales), largest_axis=quantiles(scales.max(1)),
                                 anisotropy=quantiles(scales.max(1)/scales.min(1)),
                                 opacity=quantiles(1/(1+np.exp(-values[3]))))
            for case, view in zip((0, 2), views, strict=True):
                rec, = [r for r in catalog if r["scene"] == scene and r["index"] == case]
                cam = prepared.preview_descriptor(spec, identity, model_pin, data, view)["camera"]
                check(cam["role"] == "train" and cam["id"] == rec["camera"] == f"train-{view:04d}" and
                      cam["size"] == [rec["width"], rec["height"]] and rec["checkpoint"] == model_pin and
                      rec["step"] == header["steps"], "Camera or model mismatch")
                blob = preview.read_verified(library/f"{scene}-{case}.png", rec["png"], 8 << 20)
                with Image.open(BytesIO(blob), formats=("PNG",)) as image:
                    check(image.mode == "RGB" and image.n_frames == 1 and list(image.size) == cam["size"] and
                          digest(image.tobytes()) == rec["rgb"], "Preview pixels changed")
                    png = np.asarray(image)
                target = data["targets"][view]
                rows.append(dict(**rec, target_sha256=digest(target.tobytes()), metrics=metrics(png, target),
                                 projection=projection(values, cam)))
            preview.read_verified(path, model_pin, preview.CHECKPOINT_LIMIT)
    check(len(rows) == 4 and "mlx.core" not in sys.modules, "Invalid diagnostic scope")
    return dict(phase=501, status="PASS", catalog=CATALOG, source=digest(Path(__file__).read_bytes()),
                dependencies={name:digest((ROOT/"mlx_gs"/(name+".py")).read_bytes()) for name in SOURCES},
                models=models, rows=rows, train_reads=4, dev_reads=0, final_reads=0, gpu=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    os.umask(0o077)
    check(not os.path.lexists(args.out), "Use a fresh output")
    result = diagnose(args.library)
    with args.out.open("x") as output:
        output.write(json.dumps(result, sort_keys=True, allow_nan=False, indent=2)+"\n")
