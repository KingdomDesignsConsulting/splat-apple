"""Audit the Phase 324 schedule screen from CPU receipts and checkpoint bytes."""

import argparse
from collections import Counter
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import mean, median

import numpy as np

from mlx_gs.training import practical_checkpoint
from audit_phase323_independent_resume import admitted, check, digest, read, resources

HERE = Path(__file__).resolve().parent
CANDIDATE_SHA = "0ceb8f9c25150b72c201eaa57bddc5960389433509c4f47c256bec7d6b9cbbba"
SEEDS = (20402, 20403, 20404)
SORTED, SHUFFLE = "sorted", "constrained-shuffle"
SAMPLES = list(range(60, 601, 60))
CAP = 2_000_000


def schedule(seed, mode):
    indices = np.arange(255)
    if mode == SHUFFLE:
        rng = np.random.default_rng(seed)
        rng.shuffle(indices[:90])
        rng.shuffle(indices[91:])
    return indices.tolist()


def compact_hash(values):
    return sha256(json.dumps(values, separators=(",", ":")).encode()).hexdigest()


def quality(metrics, dev_names):
    rows = metrics["per_view"]
    check([r["name"] for r in rows] == dev_names and
          all(0 <= r["interactions"] <= CAP for r in rows), "Invalid development views or interactions")
    for key in ("psnr", "ssim"):
        check(all(math.isfinite(r[key]) for r in rows) and
              math.isclose(mean(r[key] for r in rows), metrics[key], rel_tol=0, abs_tol=1e-10),
              "Development aggregate differs from per-view measurements")


def state_sha(arrays):
    fields = practical_checkpoint.FIELDS
    rows = (
        [arrays["parameter_"+k] for k in fields] +
        [arrays[m+"_"+k] for k in fields for m in ("m", "v")] +
        [np.array(600, dtype=np.uint64)] * len(fields) +
        [arrays[k] for k in ("ids", "parents", "score", "observations")]
    )
    value_hash = sha256()
    for array in rows:
        data = np.ascontiguousarray(array)
        value_hash.update(repr((data.shape, data.dtype.str)).encode())
        value_hash.update(data.tobytes())
    return value_hash.hexdigest()


def worker(parent, job, date_dir, manifest, raw, train, dev):
    name = parent["name"]
    path = date_dir/(name+".json")
    marker, row, log = read(path.with_suffix(".checkpoint.json")), read(path), path.with_suffix(".log")
    check(parent["checkpoint"] == marker and parent["result"] == row and not parent.get("reused_from")
          and job == row["job"] == marker["job"] and row["status"] == "PASS" and marker["returncode"] == 0
          and marker["manifest"] == manifest and digest(path) == marker["report_sha"]
          and digest(log) == marker["log_sha"], "Worker receipt chain differs")
    check(row["dependency_inventory_sha"] == raw["runtime_dependency_sha256"], "Isolated dependencies differ")
    r = row["result"]
    continuation = r["continuation_pass"]
    checksum_fields = ["checkpoint_sha256", "step600_state_sha256"]
    if continuation:
        checksum_fields.append("step601_state_sha256")
    check(type(continuation) is bool and set(row["output_checksums"]) == set(checksum_fields) and
          all(row["output_checksums"][k] == r[k] for k in checksum_fields),
          "Checkpoint receipt checksums differ")
    # Resolve the checkpoint at its original retained location, without trusting its contents.
    original = Path(marker["original"]) / (name+".private.splat")
    check(digest(original) == r["checkpoint_sha256"], "Original checkpoint SHA differs")
    header, arrays = practical_checkpoint.load(original, r["identity"])
    check(header["steps"] == 600 and header["runtime"]["seed"] == job["seed"]
          and 128 <= header["population"] <= 6144 and state_sha(arrays) == r["step600_state_sha256"],
          "Authenticated checkpoint state differs")
    plan = schedule(job["seed"], job["mode"])
    ordered = [train[i] for i in plan]
    exposure = Counter((train * 3)[:600])
    recorded = r["sampler"]
    check(header["runtime"]["sampler_order"] == plan and recorded["indices"] == plan
          and recorded["names"] == ordered and recorded["indices_sha256"] == compact_hash(plan)
          and recorded["names_sha256"] == compact_hash(ordered) and recorded["step601_view"] == train[90]
          and ordered[90] == train[90] and recorded["counts_through_600"] == exposure, "Sampler contract differs")
    steps = r["steps"]
    names = [s["view"] for s in steps]
    check(len(steps) == 600 and names == (ordered*3)[:600] and Counter(names) == exposure
          and [s["step"] for s in steps] == list(range(1, 601)), "Executed camera schedule differs")
    check(all(128 <= s["population"] <= 6144 and math.isfinite(s["loss"]) and
              s["ms"] > 0 and math.isfinite(s["ms"]) for s in steps), "Invalid step telemetry")
    if continuation:
        check(len(r["continuation_max_deltas"]) == 24 and
              all(math.isfinite(v) and v >= 0 for v in r["continuation_max_deltas"]),
              "Incomplete continuation receipt")
    else:
        check("AssertionError" in log.read_text() and "continuation_max_deltas" not in r,
              "A failed recovery has no retained assertion log")
    quality(r["initial"], dev)
    prior = 0.0
    check([p["step"] for p in r["curve"]] == SAMPLES, "Development cadence differs")
    for p in r["curve"]:
        quality(p["metrics"], dev)
        check(prior <= p["model_ready_seconds"] <= p["observed_seconds"] <= r["elapsed_seconds"]
              and math.isfinite(p["observed_seconds"]), "Invalid development time")
        prior = p["observed_seconds"]
    resource = resources(r["resource_samples"], [s["memory"] for s in steps])
    evidence = dict(
        seed=job["seed"], mode=job["mode"], worker_sha256=digest(path), log_sha256=digest(log),
        marker_sha256=digest(path.with_suffix(".checkpoint.json")), admitted_gpu_pct=admitted(marker),
        admitted_free_pct=marker["free_memory_pct"], checkpoint_sha256=r["checkpoint_sha256"],
        continuation_pass=continuation,
        max_continuation_delta=max(r.get("continuation_max_deltas", ()), default=None),
        emitted_state_fields=len(arrays),
        elapsed_seconds=r["elapsed_seconds"], development_endpoint=dict(
            psnr=r["curve"][-1]["metrics"]["psnr"], ssim=r["curve"][-1]["metrics"]["ssim"]),
        first_observed={key: first_observed(r, field, target) for key, field, target in
                        (("psnr_14", "psnr", 14), ("psnr_16", "psnr", 16), ("ssim_040", "ssim", .40))},
        resource=resource,
    )
    return r, evidence


def first_observed(r, field, target):
    if r["initial"][field] >= target:
        return dict(step=0, seconds=0.)
    match = next((p for p in r["curve"] if p["metrics"][field] >= target), None)
    return dict(step=match["step"], seconds=match["observed_seconds"]) if match else None


def latest(r, budget):
    rows = [p for p in r["curve"] if p["observed_seconds"] <= budget]
    if not rows:
        return dict(step=0, seconds=0., psnr=r["initial"]["psnr"], ssim=r["initial"]["ssim"])
    last = rows[-1]
    return dict(step=last["step"], seconds=last["observed_seconds"],
                psnr=last["metrics"]["psnr"], ssim=last["metrics"]["ssim"])


def screen(cells):
    result = []
    for seed in SEEDS:
        frozen, shuffle = (cells[seed, mode] for mode in (SORTED, SHUFFLE))
        check(all(frozen[key] == shuffle[key] for key in ("identity", "cloud_sha256", "initial",
                  "prepared_arrays_sha256")), "Pair does not share initial inputs")
        a, b = (r["curve"][-1]["metrics"] for r in (frozen, shuffle))
        budget = min(r["curve"][-1]["observed_seconds"] for r in (frozen, shuffle))
        first, second = (latest(r, budget) for r in (frozen, shuffle))
        result.append(dict(seed=seed, control_continuation=frozen["continuation_pass"],
                           shuffle_continuation=shuffle["continuation_pass"], endpoint_psnr_delta=b["psnr"]-a["psnr"],
                           endpoint_ssim_delta=b["ssim"]-a["ssim"],
                           elapsed_ratio=shuffle["elapsed_seconds"]/frozen["elapsed_seconds"],
                           equal_time_psnr_delta=second["psnr"]-first["psnr"],
                           common_seconds=budget, filename_at_equal_time=first, shuffled_at_equal_time=second))
    aggregate = dict(
        endpoint_psnr=median(p["endpoint_psnr_delta"] for p in result),
        endpoint_ssim_min=min(p["endpoint_ssim_delta"] for p in result),
        elapsed=median(p["elapsed_ratio"] for p in result),
        equal_time_psnr=median(p["equal_time_psnr_delta"] for p in result))
    gates = dict(recovery=all(p["control_continuation"] and p["shuffle_continuation"] for p in result),
                 endpoint_psnr=aggregate["endpoint_psnr"] >= .30, endpoint_ssim=aggregate["endpoint_ssim_min"] >= -.005,
                 elapsed=aggregate["elapsed"] <= 1.05, equal_time_psnr=aggregate["equal_time_psnr"] >= 0)
    return dict(pairs=result, aggregate=aggregate, gates=gates, screen_pass=all(gates.values()))


def audit(path):
    raw = read(path)
    check(raw["phase"] == "324" and raw["status"] == "PASS" and raw["reused"] == 0
          and raw["executed_verified"] == len(raw["workers"]) == 6, "Expected six completed phase workers")
    manifest = raw["manifest"]
    folder = path.with_name(path.stem+"_artifacts")
    check(read(folder/"manifest.json") == manifest and manifest["phase"] == "324" and
          all(digest(HERE.parent/name) == sha for name, sha in manifest["scripts"].items()) and
          manifest["scripts"]["../../../../mlx_gs/training/deterministic_shape.py"] == CANDIDATE_SHA,
          "Manifest source/candidate differs")
    check(read(folder/"wheel_cache_manifest.json") == read(HERE/"wheels.json"), "Pinned wheel inventory differs")
    lock = raw["lock_events"]
    check([e["event"] for e in lock] == ["acquired", "owner_closed"] and lock[0]["pid"] == lock[1]["pid"],
          "Lease endpoints mismatch")
    protocol = read(HERE/"bonsai_protocol.json")["views"]
    train, dev = (sorted(v["name"] for v in protocol if v["role"] == role) for role in ("train", "dev"))
    expected = [(seed, mode) for index, seed in enumerate(SEEDS)
                for mode in ((SORTED, SHUFFLE) if index != 1 else (SHUFFLE, SORTED))]
    jobs = manifest["jobs"]
    check([(job["seed"], job["mode"]) for job in jobs] == expected, "Counterbalanced matrix differs")
    cells = {}
    evidence = []
    original = read(HERE/"phase295_review/physical_audit.json")["workers"]
    for parent, job in zip(raw["workers"], jobs, strict=True):
        result, receipt = worker(parent, job, folder, manifest, raw, train, dev)
        seed, block = job["seed"], job["block"]
        bundle = path.parent/"prepared-inputs"/f"p295-center-{seed}"/"receipt.json"
        endpoint = path.parent/"phase295-20261208-215834_artifacts"/f"real_bonsai_4096x256x192_{block}_dynamic-frozen.endpoint.json"
        check(job["candidate_sha256"] == CANDIDATE_SHA and digest(bundle) == job["input_receipt_sha256"]
              and result["prepared_arrays_sha256"] == read(bundle)["initial_state_sha256"]
              and result["cloud_sha256"] == job["cloud_sha256"] == original[block]["hashes"]["cloud"]
              and digest(endpoint) == job["original_endpoint_sha256"] == original[block]["hashes"]["endpoint"]
              and result["identity"] == read(endpoint)["identity"], "Original seed input bindings differ")
        cells[seed, job["mode"]] = result
        evidence.append(receipt)
    verification = screen(cells)
    paired = [{k:v for k,v in x.items() if k not in ("filename_at_equal_time", "shuffled_at_equal_time")}
              for x in verification["pairs"]]
    check(raw["matrix"] == dict(pairs=paired, gates=verification["gates"], screen_pass=verification["screen_pass"]),
          "Supervisor schedule-screen decision differs")
    return dict(phase="324", report_sha256=digest(path), checked_source_count=len(manifest["scripts"]),
                dependency_inventory_sha256=raw["runtime_dependency_sha256"],
                schedule_screen=verification, workers=evidence)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    print(json.dumps(audit(parser.parse_args().report), indent=2, allow_nan=False))
