"""Score a frozen Living Room splat on separately localized flythrough frames."""
import argparse
import json
import os
from pathlib import Path
import re
import resource
import signal
from time import monotonic

import ablate
import fit
import numpy as np
from PIL import Image, ImageDraw, ImageFont

SIZE = (640, 360)
EXACT = {
    "ablate.py": "d128f303e829390fdd31105cd5cb2495f2ffa968659c6aabb7e76c13900eb38d",
    "cpu.cpp": "2732c053aed791f4685b090c8c9f26fc89656ea780c2d2361b5d5ebdef8f5326",
    "reference.py": "1f5634a869d40e98ce3f24dd0b146046a590f7d373e8e76401f0d4e5f9e7f019",
}
EVAL_FRAME = re.compile(r"Eval_[0-9]{4}\.jpg")


def verified(path, expected):
    fit.check(path.is_file() and not path.is_symlink() and fit.digest(path) == expected,
              f"Unexpected file identity: {path.name}")


def read(path, expected):
    verified(path, expected)
    return json.loads(path.read_bytes())


def source_data(args):
    model = read(args.model / "report.json", args.model_pin)
    localization = read(args.poses, args.poses_pin)
    fit.check(model["status"] == localization["status"] == "PASS" and
              localization["stage"] == "localize" and model["flythrough_reads"] == 0, "Scope mismatch")
    cameras = read(args.model / "cameras.json", model["cameras"])
    fit.check(cameras["original_map"] == model["map"], "Unknown normalized map")
    fit.check(localization["map"] == args.map_receipt_pin, "Model and query maps differ")
    fit.check(len(localization["accepted"]) + len(localization["rejected"]) == 24, "Missing test frames")
    ordered = sorted(localization["accepted"], key=lambda row: row["source_frame"])
    fit.check(len({row["name"] for row in ordered}) == len(ordered), "Duplicate test frame")
    fit.check(len({row["source_frame"] for row in ordered}) == len(ordered), "Duplicate test timestamp")
    arms = []
    for file, pin in (("seed.bin", model["seed"]), ("living-room.bin", model["output"])):
        path = args.model / file
        verified(path, pin)
        rows = np.fromfile(path, "<f4").reshape(-1, 16)
        fit.check(len(rows) == model["points"] and np.isfinite(rows).all(), "Invalid splats")
        arms.append(rows)
    return cameras, localization, ordered, arms


def paired_render(exe, case, calibration, origin, arms, photos, out):
    fit.check(EVAL_FRAME.fullmatch(case["name"]), "Expected held-out name")
    photo = photos / case["name"]
    verified(photo, case["sha256"])
    with Image.open(photo) as original:
        fit.check(original.size == tuple(calibration["size"]), "Held-out photo dimensions")
        target = np.asarray(original.convert("RGB").resize(SIZE, Image.Resampling.LANCZOS))
    pos = np.asarray(case["w2c"], dtype=float)
    rotation = pos[:, :3]
    fit.check(pos.shape == (3, 4) and np.isfinite(pos).all() and
              np.allclose(rotation @ rotation.T, np.eye(3), atol=1e-6) and
              abs(np.linalg.det(rotation) - 1) < 1e-6, "Invalid held-out pose")
    eye = -rotation.T @ pos[:, 3]
    eye = (eye - np.array(origin["center"])) / origin["radius"]
    lens = fit.raster_intrinsics(calibration["intrinsics"], calibration["size"], SIZE)
    score = dict(index=int(case["source_frame"]), target=case["sha256"], arms=[])
    images = [target]
    for name, rows in zip(("seed", "fit"), arms, strict=True):
        rgb, proof = ablate.raster(exe, rows, *SIZE, rotation, eye, lens)
        measure = ablate.ref.metrics(rgb, target)
        image = out / f"{case['source_frame']:04d}-{name}.jpg"
        with image.open("xb") as stream:
            Image.fromarray(rgb).save(stream, format="JPEG", quality=92, subsampling=0)
        score["arms"].append(dict(arm=name, image=fit.digest(image), **measure, **proof))
        images.append(rgb)
    return score, images


def layout(rows, out):
    if not rows:
        return None
    w, h = 384, 216
    poster = Image.new("RGB", (3*w, len(rows)*(h+34)), "#15171b")
    draw = ImageDraw.Draw(poster)
    font = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial.ttf", 17)
    for y, (index, images) in enumerate(rows):
        for x, (label, rgb) in enumerate(zip(("Held-out video frame", "Initial splat", "First appearance fit"),
                                            images, strict=True)):
            xx, yy = x*w, y*(h+34)
            draw.text((xx+8, yy+7), label, font=font, fill="white")
            poster.paste(Image.fromarray(rgb).resize((w,h),Image.Resampling.LANCZOS), (xx, yy+34))
    path = out / "flythrough-comparison.jpg"
    with path.open("xb") as stream:
        poster.save(stream, format="JPEG", quality=93)
    return fit.digest(path)


def main(args):
    os.umask(0o077)
    start = monotonic()
    signal.alarm(240)
    args.out.mkdir(mode=0o700)
    for name, pin in EXACT.items():
        verified(Path(__file__).with_name(name), pin)
    cameras, localization, ordered, model = source_data(args)
    selected = set(np.linspace(0, len(ordered)-1, min(5, len(ordered))).astype(int)) if ordered else set()
    scores, panels = [], []
    if ordered:
        exe = ablate.compile_checked(args.out)
        for i, case in enumerate(ordered):
            score, images = paired_render(exe, case, localization, cameras, model, args.photos, args.out)
            scores.append(score)
            if i in selected:
                panels.append((score["index"], images))
    pooled={}
    if scores:
        for k,name in enumerate(("seed", "fit")):
            measured = [s["arms"][k] for s in scores]
            pooled[name] = dict(psnr=-10 * np.log10(np.mean([x["mse"] for x in measured])),
                                ssim=float(np.mean([x["ssim"] for x in measured])),
                                occupied=float(np.mean([x["coverage_half"] for x in measured])))
    fit.write(args.out / "report.json", dict(status="PASS", scope="Localized held-out frames only; rejected poses excluded from image scores",
              model=args.model_pin, poses=args.poses_pin, source=fit.digest(Path(__file__)), registered=len(ordered),
              rejected=len(localization["rejected"]), tested=len(scores), metrics=pooled, scores=scores,
              sheet=layout(panels, args.out), raw_video_reads=0, training_updates=0,
              elapsed=monotonic()-start, peak_rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--model", type=Path, required=True)
    cli.add_argument("--model-pin", required=True)
    cli.add_argument("--poses", type=Path, required=True)
    cli.add_argument("--poses-pin", required=True)
    cli.add_argument("--map-receipt-pin", required=True)
    cli.add_argument("--photos", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    main(cli.parse_args())
