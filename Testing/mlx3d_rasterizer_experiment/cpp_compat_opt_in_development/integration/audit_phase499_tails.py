"""Independent CPU audit of two native and two cropped Room renderer workers."""
import argparse
from datetime import datetime
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import run_phase181_matched_capacity as admission
from qualification_common import ROOT, HERE, digest, write_report
from run_phase140_143 import label

sys.path.insert(0, str(ROOT))
from mlx_gs import preview_checkpoint as preview
from mlx_gs.training.keyfix_identity import checkpoint_identity

ORDER = ("original", "wide", "wide", "original")
CLEAN = ["Note: No thermal warning level has been recorded",
         "Note: No performance warning level has been recorded",
         "Note: No CPU power status has been recorded"]
WIDTHS = (1024, 896, 768, 640, 512)


def check(ok, detail):
    if not ok:
        raise ValueError(detail)


def read(path, pin):
    return json.loads(preview.read_verified(path, pin, 32 << 20), object_pairs_hook=preview.unique_object)


def stamp(text):
    date = datetime.fromisoformat(text)
    check(date.tzinfo is not None, "Unzoned time")
    return date.timestamp()


def sources(items):
    for name, pin in items.items():
        path = (HERE / name).resolve(strict=True)
        check(path.is_relative_to(ROOT) and digest(path) == pin, "Source identity: " + name)


def receipt(path, pin, phase, count):
    report = read(path, pin)
    folder = path.with_name(path.stem + "_artifacts")
    manifest = report["manifest"]
    check(report["status"] == "PASS" and report["phase"] == manifest["phase"] == phase and
          report["executed_verified"] == len(report["workers"]) == len(manifest["jobs"]) == count and
          report["reused"] == 0 and Path(report["artifacts"]).resolve(strict=True) == folder and
          json.loads((folder / "manifest.json").read_bytes()) == manifest, "Controller receipt")
    sources(manifest["scripts"])
    opened, closed = report["lock_events"]
    check(opened["event"] == "acquired" and closed["event"] == "owner_closed" and
          opened["path"] == closed["path"] and opened["pid"] == closed["pid"] and
          stamp(opened["utc"]) < stamp(closed["utc"]), "Lease sequence")
    peaks = []
    for row, job in zip(report["workers"], manifest["jobs"], strict=True):
        marker, worker = row["checkpoint"], row["result"]
        with patch.object(admission, "CEILING", 15):
            check(row["name"] == label(job) and job["stage"] == phase and
                  admission.verify(folder, label(job), job, manifest) == (marker, worker) and
                  Path(marker["original"]).resolve(strict=True) == folder and
                  worker["dependency_inventory_sha"] == report["runtime_dependency_sha256"], "Worker binding")
        pair = marker["gate"]["confirmations"]
        check(stamp(opened["utc"]) <= stamp(pair[0]["utc"]) < stamp(pair[1]["utc"]) <=
              stamp(marker["completed_utc"]) <= stamp(closed["utc"]), "Admission outside lease")
        peaks.extend(s["utilization_pct"] for s in pair)
    check(max(peaks) == report["peak_admitted_pct"] <= 15, "Admission peak")
    return report, folder


def estimate(fields, camera, width, height):
    # Vectorized direct covariance and closed-form largest eigenvalue. No conic inversion.
    means, scales, quats = [fields[key].astype(np.float64) for key in ("means", "scales", "quaternions")]
    matrix = np.asarray(camera["w2c"])
    f = width / 384
    fx, fy, cx, cy = camera["intrinsics"]
    rot = matrix[:3, :3]
    xyz = means @ rot.T + matrix[:3, 3]
    active = xyz[:, 2] > .01
    x, y, z = xyz[active].T
    uv = np.column_stack(((fx*x/z + cx + .5)*f - .5, (fy*y/z + cy + .5 - 128)*f + (height-1)/2))
    q = quats[active]
    a, b, c, d = (q / np.sqrt((q*q).sum(axis=1)[:, None] + 1e-12)).T
    rotations = np.stack((1-2*(c*c+d*d), 2*(b*c-a*d), 2*(b*d+a*c),
                          2*(b*c+a*d), 1-2*(b*b+d*d), 2*(c*d-a*b),
                          2*(b*d-a*c), 2*(c*d+a*b), 1-2*(b*b+c*c)), axis=-1).reshape(-1, 3, 3)
    factors = (rot @ rotations) * np.exp(scales[active, None, :])
    dx = fx*f/z[:, None]*(factors[:, 0] - (x/z)[:, None]*factors[:, 2])
    dy = fy*f/z[:, None]*(factors[:, 1] - (y/z)[:, None]*factors[:, 2])
    xx, yy, xy = (dx*dx).sum(axis=1) + .3, (dy*dy).sum(axis=1) + .3, (dx*dy).sum(axis=1)
    largest = (xx + yy + np.hypot(xx - yy, 2*xy)) / 2
    radius = np.minimum(1000, np.ceil(3*np.sqrt(largest)))[:, None]
    last = np.array([(width-1)//16, (height-1)//16])
    check(np.isfinite(uv).all() and np.isfinite(radius).all(), "Nonfinite plan")

    def count(pad):
        low = np.clip(np.floor((uv-radius-pad)/16), 0, last)
        high = np.clip(np.floor((uv+radius+pad)/16), 0, last)
        return int(np.sum(np.prod(high-low+1, axis=1)))

    return dict(size=[width, height], nominal=count(0), padded=count(2))


def plans():
    path = Path(os.environ["ROOM499_REPORT"]).resolve(strict=True)
    pin = os.environ["ROOM499_SHA"]
    phase = read(path, pin)["phase"]
    check(phase == "498" or (phase == "475G" and pin ==
          "473de85722ae162a03f43c6536b46b45739f41c43dabed7ff017cba0594e080f"), "Unknown workflow")
    report, folder = receipt(path, pin, phase, 4)
    matrix = report["matrix"]
    ref, prefix, resumed, image = matrix["rows"]
    check(matrix["rows"] == [r["result"]["result"] for r in report["workers"]] and
          matrix["train_views"] == matrix["endpoint"] == 255 and matrix["endpoint_fields"] == 19 and
          matrix["exact_recovery"] and prefix["events"] + resumed["events"] == ref["events"] and
          ref["checkpoint_sha256"] == resumed["checkpoint_sha256"] == image["checkpoint_sha256"] and
          ref["preview_frame_sha256"] == resumed["preview_frame_sha256"] == image["preview_frame_sha256"],
          "Wrong recovered control")
    entry = report["workers"][2]
    private = folder / (entry["name"] + ".private")
    desc, header, fields = preview.load_preview(private / "preview.json", resumed["preview_descriptor_sha256"],
                                                 private / "model.splat")
    cam = desc["camera"]
    model = checkpoint_identity(entry["result"]["job"]["descriptor_sha256"])
    check(header["identity"] == desc["identity"] == model and header["sh"] == 0 and
          header["runtime"]["seed"] == 20402 and header["steps"] == 255 and
          header["population"] == resumed["population"] and cam["id"] == "train-0251" and cam["role"] == "train" and
          cam["size"] == [384, 256] and desc["renderer"] == preview.KEYFIX_RENDERER and
          desc["checkpoint_sha256"] == resumed["checkpoint_sha256"], "Control identity or camera")
    try:
        preview.validate_descriptor(dict(desc, camera=dict(cam, size=[2560, 1440])))
    except ValueError as exc:
        check(str(exc) == "Camera dimensions exceed the preview bounds", "Wrong QHD refusal")
    else:
        raise ValueError("QHD unexpectedly accepted")
    native = estimate(fields, cam, 384, 256)
    qhd = estimate(fields, cam, 2560, 1440)
    candidates = [estimate(fields, cam, w, 9*w//16) for w in WIDTHS]
    chosen = next(p for p in candidates if 0 < p["nominal"] <= p["padded"] < 1_800_000)
    check(0 < native["nominal"] == resumed["preview_interactions"] <= native["padded"] < 1_800_000, "Native plan")
    return {arm: dict(stage="499", mode=arm, seed=20402, kind="real", workload="room-tails", block=0,
                      density=str(header["population"]), gpu_ceiling=15, workflow=pin, qhd=qhd, public_rejected=True,
                      plans=candidates, original=native, selected=selected, anchor=resumed["preview_frame_sha256"])
            for arm, selected in (("original", native), ("wide", chosen))}


def percentile(values, pct):
    # Linear interpolation between the adjacent order statistics on [0, n - 1].
    i, remainder = divmod(pct * (len(values)-1), 100)
    return ((100-remainder)*values[i] + remainder*values[i+1]) / 100


def validate_worker(result, plan):
    rows = result["rows"]
    hosts = result["hosts"]
    check(len(rows) == 260 and len(hosts) == 10 and
          all(h["thermal"].splitlines() == CLEAN and 20 <= h["free_memory_pct"] <= 100 and
              h["legacy_workers"] == [] for h in hosts), "Host coverage")
    check(len(result["worker_resources"]) == 2 and
          all(20 <= r["free_pct"] <= 100 and r["thermal"].splitlines() == CLEAN and
              0 <= r["allocator"]["active"] + r["allocator"]["cache"] <= 13 * 2**30
              for r in result["worker_resources"]), "Worker resources")
    expected = plan["anchor"] if plan["mode"] == "original" else rows[0]["frame"]
    check(preview.SHA256.fullmatch(expected), "Invalid frame digest")
    high = 0
    for i, item in enumerate(rows):
        mem = item["memory"]
        usage = mem["active_bytes"] + mem["cache_bytes"]
        check(item["warmup"] is (i < 4) and item["device"] == "Apple M4" and item["frame"] == expected and
              type(item["seconds"]) is float and math.isfinite(item["seconds"]) and item["seconds"] > 0 and
              0 < item["interactions"] == plan["selected"]["nominal"] <= 2_000_000 and
              0 <= mem["active_bytes"] <= mem["peak_bytes"] and mem["cache_bytes"] >= 0 and
              usage <= 13 * 2**30, "Worker frame, clock, memory or interactions")
        high = max(high, usage)
    ms = sorted(1000*r["seconds"] for r in rows[4:])
    stats = dict(median_ms=(ms[127]+ms[128])/2, p95_ms=percentile(ms, 95),
                 p99_ms=percentile(ms, 99), max_ms=ms[-1])
    check(all(value == result[name] for name, value in stats.items()), "Tail statistic differs")
    return dict(arm=plan["mode"], frame=expected, peak_live_cache=high, warmups=4, measured=256, **stats)


def audit(args):
    arms = plans()
    prepared = {}
    for key, path, pin in zip(("original", "wide"), args.preflights, args.cpu_pins, strict=True):
        data = read(path, pin)
        scripts = data["source_sha256"]
        sources(scripts)
        check(data == dict(status="PASS", phase="499", jobs=[arms[key]], image_reads=0, source_sha256=scripts)
              and {"run_phase499_tails.py", "phase291_320/PHASE499_CONTRACT.md",
                   "../../../../mlx_gs/training/gradient_reference.py",
                   "../../../../mlx_gs/preview_checkpoint.py"} <= scripts.keys(), "CPU plan or provenance")
        prepared[key] = scripts
    check(prepared["original"] == prepared["wide"], "Mismatched CPU preflights")
    check(len(set(args.pins)) == 4 and len({p.resolve(strict=True) for p in args.reports}) == 4, "Reused report")
    workers, previous, sources0, owners = [], 0., None, set()
    for arm, path, pin in zip(ORDER, args.reports, args.pins, strict=True):
        report, folder = receipt(path.resolve(strict=True), pin, "499", 1)
        start, end = report["lock_events"]
        check(stamp(start["utc"]) > previous, "Overlap or wrong order")
        previous = stamp(end["utc"])
        owners.add(start["pid"])
        manifest = report["manifest"]
        scripts = manifest["scripts"]
        check((sources0 is None or sources0 == scripts) and prepared[arm].items() <= scripts.items() and
              manifest["jobs"] == [arms[arm]], "Mixed sources or wrong arm")
        sources0 = scripts
        worker = report["workers"][0]["result"]
        result = report["matrix"]
        checksum = sha256(json.dumps(result, sort_keys=True, allow_nan=False).encode()).hexdigest()
        check(worker["result"] == result and worker["output_checksums"] == {"result": checksum}, "Matrix digest")
        workers.append(validate_worker(result, arms[arm]))
    check(len(owners) == 4, "Expected four fresh owners")
    spreads = {}
    for key in ("original", "wide"):
        pair = [w for w in workers if w["arm"] == key]
        check(len(pair) == 2 and pair[0]["frame"] == pair[1]["frame"], "Float frame mismatch")
        ratios = {metric: max(w[metric] for w in pair)/min(w[metric] for w in pair)
                  for metric in ("median_ms", "p99_ms")}
        spreads[key] = dict(ratios, stable=max(ratios.values()) <= 1.10)
    check("mlx.core" not in sys.modules, "Unexpected GPU import")
    return dict(status="PASS", phase=499, source_sha256=digest(Path(__file__)), reports=args.pins,
                preflights=args.cpu_pins, workflow=arms["original"]["workflow"], plans=arms,
                workers=workers, exact=True, measured=1024, warmups=16, image_reads=0,
                spreads=spreads, timing="STABLE" if all(s["stable"] for s in spreads.values()) else "INCONCLUSIVE")


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--reports", required=True, type=Path, nargs=4)
    cli.add_argument("--pins", required=True, nargs=4)
    cli.add_argument("--preflights", required=True, type=Path, nargs=2)
    cli.add_argument("--cpu-pins", required=True, nargs=2)
    cli.add_argument("--out", required=True, type=Path)
    args = cli.parse_args()
    os.umask(0o077)
    check(not os.path.lexists(args.out), "Use fresh audit output")
    try:
        result = audit(args)
    except Exception as exc:
        write_report(args.out, dict(phase=499, status="FAIL", reports=args.pins, detail=str(exc)))
        raise
    write_report(args.out, result)


if __name__ == "__main__":
    main()
