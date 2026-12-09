"""Verify Phase 296 receipts and compare matched development trajectories on CPU."""
import argparse
from collections import Counter
import hashlib
import numpy as np
import json
from pathlib import Path
from statistics import mean, median
import math

from qualification_common import HERE, digest
from run_phase140_143 import label
from run_phase181_matched_capacity import verify


def check(ok, detail):
    if not ok:
        raise ValueError(detail)


def quality(sample, names):
    rows = sample["per_view"]
    check([r["name"] for r in rows] == names, "Development view identity changed")
    for key in ("psnr", "ssim"):
        check(math.isclose(mean(r[key] for r in rows), sample[key], abs_tol=1e-10),
              "Per-view aggregation differs")


def at_time(result, seconds):
    eligible = [p for p in result["curve"] if p["observed_seconds"] <= seconds]
    return (eligible[-1]["metrics"] if eligible else result["initial"])["psnr"]


def read_worker(job, manifest, parent_row, directory, train, dev):
    marker, raw = verify(directory, label(job), job, manifest)
    check(marker == parent_row["checkpoint"] and raw == parent_row["result"], "Parent receipt differs")
    result = raw["result"]
    path = Path(marker["original"]) / (label(job) + ".private.splat")
    check(digest(path) == result["checkpoint_sha256"], "Original private checkpoint differs")
    schedule = [s["view"] for s in result["steps"]]
    check(len(schedule) == 600 and set(schedule[:255]) == set(train) and
          schedule == (schedule[:255]*3)[:600], "Training cycle mismatch")
    check(Counter(schedule) == Counter((train*3)[:600]), "Training exposure counts changed")
    check(schedule[600 % 255] == train[600 % 255], "Continuation camera changed")
    indices = np.arange(255)
    if job["mode"] == "constrained-shuffle":
        rng = np.random.default_rng(job["seed"])
        rng.shuffle(indices[:90])
        rng.shuffle(indices[91:])
    indices = indices.tolist()
    expected_names = [train[i] for i in indices]
    sampler = result["sampler"]
    for key, values in (("indices",indices),("names",expected_names)):
        expected_sha = hashlib.sha256(json.dumps(values,separators=(",",":")).encode()).hexdigest()
        check(sampler[key] == values and sampler[key+"_sha256"] == expected_sha, "Schedule identity changed")
    check(schedule == (expected_names*3)[:600] and sampler["counts_through_600"] == Counter(schedule)
          and sampler["step601_view"] == train[90], "Recorded and executed schedule differ")
    quality(result["initial"], dev)
    check([p["step"] for p in result["curve"]] == list(range(60,601,60)), "Sampling cadence changed")
    for p in result["curve"]:
        quality(p["metrics"],dev)
    check(all(s["memory"]["active"] + s["memory"]["cache"] <= 13*2**30 for s in result["steps"]),
          "Allocator ceiling exceeded")
    return result, schedule == (train*3)[:600]


def compare(path):
    from run_phase296_camera_order import jobs

    raw = json.loads(path.read_text())
    manifest = raw["manifest"]
    expected = jobs("296")
    check(raw["status"] == "PASS" and manifest["jobs"] == expected and len(raw["workers"]) == 6,
          "Incomplete or different six-worker matrix")
    for name,h in manifest["scripts"].items():
        check(digest(HERE/name) == h, "Manifest source differs: " + name)
    protocol = json.loads((HERE/"phase291_320/bonsai_protocol.json").read_text())
    names = lambda role: sorted(v["name"] for v in protocol["views"] if v["role"] == role)
    train, dev = names("train"), names("dev")
    directory = path.with_name(path.stem+"_artifacts")
    cells = {}
    by_name = {r["name"]: r for r in raw["workers"]}
    for job in expected:
        result, sorted_cycle = read_worker(job,manifest,by_name[label(job)],directory,train,dev)
        check(by_name[label(job)]["result"]["dependency_inventory_sha"] == raw["runtime_dependency_sha256"],
              "Worker dependency inventory differs")
        cell = job["seed"], sorted_cycle
        check(cell not in cells, "Duplicate seed or schedule")
        cells[cell] = result
    pairs = []
    for seed in (20402,20403,20404):
        control, candidate = cells[seed,True], cells[seed,False]
        check(control["identity"] == candidate["identity"] and control["cloud_sha256"] == candidate["cloud_sha256"] and
              control["initial"] == candidate["initial"], "Inputs or initial metrics differ")
        common = min(r["curve"][-1]["observed_seconds"] for r in (control,candidate))
        a,b = (r["curve"][-1]["metrics"] for r in (control,candidate))
        pairs.append(dict(seed=seed, endpoint_psnr_delta=b["psnr"]-a["psnr"],
                          endpoint_ssim_delta=b["ssim"]-a["ssim"],
                          elapsed_ratio=candidate["elapsed_seconds"]/control["elapsed_seconds"],
                          common_seconds=common, equal_time_psnr_delta=at_time(candidate,common)-at_time(control,common)))
    gates = dict(endpoint_psnr=median(p["endpoint_psnr_delta"] for p in pairs) >= .30,
                 endpoint_ssim=all(p["endpoint_ssim_delta"] >= -.005 for p in pairs),
                 elapsed=median(p["elapsed_ratio"] for p in pairs) <= 1.05,
                 equal_time_psnr=median(p["equal_time_psnr_delta"] for p in pairs) >= 0)
    return dict(pairs=pairs,gates=gates,screen_pass=all(gates.values()),report_sha256=digest(path))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report",type=Path)
    print(json.dumps(compare(parser.parse_args().report), indent=2, allow_nan=False))
