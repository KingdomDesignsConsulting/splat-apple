"""Verify the Room study receipts and emit source-safe aggregate evidence."""

import argparse
from collections import Counter
from hashlib import sha256
import json
import math
from pathlib import Path
import re
from statistics import median

import numpy as np

from mlx_gs.training import practical_checkpoint
from audit_phase323_independent_resume import admitted, check, digest, read, resources
from audit_phase324_independent_schedule import (
    CANDIDATE_SHA, SAMPLES, SEEDS, SHUFFLE as PRIOR_SHUFFLE, SORTED,
    compact_hash, first_observed, latest, quality, schedule, state_sha,
)

HERE = Path(__file__).resolve().parent
SPLIT = HERE / "phase325_room_metadata_split.json"
SPLIT_SHA = "adce91b1fb6ee72c700b60c729d5942db96ab9ceb0348292dbe07593f28f8952"
ORIGINAL, DERIVATIVE, SHUFFLE = "original-filename", "derivative-filename", "derivative-shuffle"
ARMS = (ORIGINAL, DERIVATIVE, SHUFFLE)
CONTRASTS = {
    "derivative": (ORIGINAL, DERIVATIVE, -.30, -.30, 1.15),
    "shuffle": (DERIVATIVE, SHUFFLE, .30, 0., 1.05),
    "combined": (ORIGINAL, SHUFFLE, .30, 0., 1.05),
}
CHECKSUMS = ("checkpoint_sha256", "step600_state_sha256", "step601_state_sha256")
ENDPOINT_FIELDS = {
    "sampler", "setup_seconds", "resource_samples", "identity", "cloud_sha256", "elapsed_seconds",
    "initial", "curve", "steps", "events", "step600_state_sha256",
}


def raw_hash(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def cloud_sha(arrays):
    h = sha256()
    for field in ("landmark_ids", "means"):
        data = np.ascontiguousarray(arrays[field])
        h.update(repr((data.shape, data.dtype.str)).encode())
        h.update(data.tobytes())
    return h.hexdigest()


def check_inputs(base, expected_sha):
    receipt_path = base / "receipt.json"
    protocol_path = base / "protocol.json"
    receipt, protocol = map(read, (receipt_path, protocol_path))
    check(digest(SPLIT) == SPLIT_SHA and digest(receipt_path) == expected_sha and
          receipt["split_sha256"] == protocol["split_sha256"] == SPLIT_SHA and
          digest(protocol_path) == receipt["protocol_sha256"] and
          receipt["phase"] == 327 and receipt["status"] == "PASS" and receipt["final_reads"] == 0,
          "Prepared Room inputset or frozen split differs")
    source_views = {r["name"]: r["role"] for r in read(SPLIT)["views"]}
    views = protocol["views"]
    check(len(views) == 311 and {r["name"]: r["role"] for r in views} == source_views and
          all(set(r) == {"name", "role"} for r in views if r["role"] == "final"),
          "Unexpected Room role or final metadata")
    roles = tuple(sorted(r["name"] for r in views if r["role"] == role) for role in ("train", "dev", "final"))
    check(tuple(map(len, roles)) == (255, 15, 41), "Unexpected Room cohort counts")
    train, dev, _ = roles
    check(receipt["map_sha256"] == protocol["map_sha256"] and
          set(receipt["map_sha256"]) == {"cameras.bin", "images.bin", "points3D.bin"} and
          all(raw_hash(x) for x in receipt["map_sha256"].values()) and
          all(raw_hash(receipt[key]) and receipt[key] == protocol[key]
              for key in ("map_receipt_sha256", "development_receipt_sha256")),
          "Training map or development receipt is unbound")
    check(set(receipt["bundles"]) == set(map(str, SEEDS)), "Unexpected seed bundle matrix")
    for seed in SEEDS:
        folder = base / f"seed-{seed}"
        record_path = folder / "receipt.json"
        arrays_path = folder / "initial_state.npz"
        pins = receipt["bundles"][str(seed)]
        record = read(record_path)
        check(digest(record_path) == pins["receipt_sha256"] and
              digest(arrays_path) == record["initial_state_sha256"] == pins["initial_state_sha256"] and
              record["protocol_sha256"] == receipt["protocol_sha256"] and record["map_sha256"] == receipt["map_sha256"] and
              record["seed"] == seed and record["camera_order"] == train+dev and record["final_reads"] == 0 and
              record["selected"] == 4096 and record["train"] == 255 and record["dev"] == 15
              and record["size"] == [256, 192], "Prepared seed receipt differs")
        with np.load(arrays_path, allow_pickle=False) as arrays:
            check(cloud_sha(arrays) == pins["cloud_sha256"], "Prepared seed cloud differs")
    return receipt, train, dev


def verify_job(job, block, pos, arm, inputs, inputset_sha):
    seed = SEEDS[block]
    bundle = inputs["bundles"][str(seed)]
    expected = dict(
        stage="327", kind="real", workload="room", density="4096x256x192",
        block=block, mode=arm, position=pos, seed=seed, steps=600, gpu_ceiling=35,
        protocol_sha256=inputs["protocol_sha256"], inputset_sha256=inputset_sha,
        input_receipt_sha256=bundle["receipt_sha256"], init_sha256=bundle["initial_state_sha256"],
        cloud_sha256=bundle["cloud_sha256"],
    )
    check(job == expected, "Frozen three-arm worker identity differs")


def check_endpoint(endpoint, result, job, train, dev, header):
    check(set(endpoint) == ENDPOINT_FIELDS and all(endpoint[k] == result[k] for k in ENDPOINT_FIELDS),
          "Private endpoint does not match completed worker")
    check(raw_hash(result["identity"]) and result["cloud_sha256"] == job["cloud_sha256"] and
          result["prepared_arrays_sha256"] == job["init_sha256"], "Runtime training identity is unbound")
    mode = PRIOR_SHUFFLE if job["mode"] == SHUFFLE else SORTED
    order = schedule(job["seed"], mode)
    ordered = [train[i] for i in order]
    exposure = Counter((train*3)[:600])
    sampler = result["sampler"]
    check(header["runtime"]["sampler_order"] == sampler["indices"] == order and
          sampler["names"] == ordered and sampler["names_sha256"] == compact_hash(ordered) and
          sampler["indices_sha256"] == compact_hash(order) and sampler["counts_through_600"] == exposure and
          sampler["step601_view"] == ordered[90] == train[90], "Prepared sampler differs")
    steps = result["steps"]
    measured = [r["view"] for r in steps]
    check([r["step"] for r in steps] == list(range(1, 601)) and measured == (ordered*3)[:600] and
          Counter(measured) == exposure and
          all(math.isfinite(r["loss"]) and math.isfinite(r["ms"]) and r["ms"] > 0 and
              128 <= r["population"] <= 6144 for r in steps), "Executed schedule or training telemetry differs")
    edits = [r["step"] for r in result["events"]]
    check(edits == sorted(set(edits)) and set(edits) <= set(range(120, 601, 120)),
          "Recorded population edit cadence differs")
    quality(result["initial"], dev)
    check(math.isfinite(result["elapsed_seconds"]) and result["elapsed_seconds"] > 0 and
          math.isfinite(result["setup_seconds"]) and result["setup_seconds"] >= 0 and
          [r["step"] for r in result["curve"]] == SAMPLES, "Development cadence differs")
    prior = 0.
    for row in result["curve"]:
        quality(row["metrics"], dev)
        check(prior <= row["model_ready_seconds"] <= row["observed_seconds"] <= result["elapsed_seconds"],
              "Invalid training observation time")
        prior = row["observed_seconds"]
    return resources(result["resource_samples"], [r["memory"] for r in steps])


def read_worker(parent, job, directory, manifest, raw, train, dev):
    name = f'real_room_4096x256x192_{job["block"]}_{job["mode"]}'
    check(parent["name"] == name and not parent.get("reused_from"), "Unexpected or reused worker")
    path = directory / (name + ".json")
    marker_path, endpoint_path, log_path = (path.with_suffix(ext) for ext in
                                             (".checkpoint.json", ".endpoint.json", ".log"))
    record, marker, endpoint = map(read, (path, marker_path, endpoint_path))
    check(parent["result"] == record and parent["checkpoint"] == marker and
          record["job"] == marker["job"] == job and marker["manifest"] == manifest and
          marker["returncode"] == 0 and record["status"] == "PASS" and
          record["dependency_inventory_sha"] == raw["runtime_dependency_sha256"] and
          digest(path) == marker["report_sha"] and digest(log_path) == marker["log_sha"],
          "Worker receipt or dependency identity differs")
    result = record["result"]
    continuation = result["continuation_pass"]
    check(type(continuation) is bool, "Missing continuation disposition")
    checks = CHECKSUMS if continuation else CHECKSUMS[:2]
    check(set(record["output_checksums"]) == set(checks) and
          all(raw_hash(result[k]) and record["output_checksums"][k] == result[k] for k in checks),
          "Continuation checksum evidence differs")
    if continuation:
        deltas = result["continuation_max_deltas"]
        check(len(deltas) == 24 and all(math.isfinite(d) and d >= 0 for d in deltas),
              "Successful continuation evidence is incomplete")
    else:
        deltas = []
        check("continuation_max_deltas" not in result and "step601_state_sha256" not in result and
              "AssertionError" in log_path.read_text(), "Failed continuation lacks the retained assertion")
    original = Path(marker["original"]) / (name + ".private.splat")
    check(original.resolve(strict=True) == path.with_suffix(".private.splat").resolve(strict=True) and
          digest(original) == result["checkpoint_sha256"], "Original private checkpoint changed or moved")
    header, arrays = practical_checkpoint.load(original, result["identity"])
    check(header["steps"] == 600 and header["runtime"]["seed"] == job["seed"] and
          header["runtime"]["policy"] == dict(interval=120, growth=128, min_points=128, max_points=6144,
                                               prune_opacity=.02, split_scale=.075) and
          header["population"] == result["steps"][-1]["population"] and
          128 <= header["population"] <= 6144 and state_sha(arrays) == result["step600_state_sha256"],
          "Authenticated checkpoint state or policy differs")
    memory = check_endpoint(endpoint, result, job, train, dev, header)
    evidence = dict(
        seed=job["seed"], mode=job["mode"], worker_sha256=digest(path), marker_sha256=digest(marker_path),
        endpoint_sha256=digest(endpoint_path), log_sha256=digest(log_path), admitted_gpu_pct=admitted(marker),
        admitted_free_pct=marker["free_memory_pct"], checkpoint_sha256=result["checkpoint_sha256"],
        step600_state_sha256=result["step600_state_sha256"], bound_initial_bundle_sha256=job["init_sha256"],
        run_input_identity=result["identity"], verified_checkpoint_tensors=len(arrays), continuation_pass=continuation,
        max_continuation_delta=max(deltas, default=None), elapsed_seconds=result["elapsed_seconds"],
        development_endpoint={k: result["curve"][-1]["metrics"][k] for k in ("psnr", "ssim")},
        first_observed={key: first_observed(result, metric, target) for key, metric, target in
                        (("psnr_14", "psnr", 14), ("psnr_16", "psnr", 16), ("ssim_040", "ssim", .40))},
        resource=memory,
    )
    return result, evidence


def screen(cells):
    matched = ("identity", "cloud_sha256", "prepared_arrays_sha256", "initial")
    contrasts = {name: [] for name in CONTRASTS}
    for seed in SEEDS:
        arms = {k: cells[seed, k] for k in ARMS}
        check(all(arms[ORIGINAL][k] == arms[DERIVATIVE][k] == arms[SHUFFLE][k] for k in matched),
              "Mismatched input across the three arms")
        first, middle, last = (r["sampler"] for r in arms.values())
        check(first["counts_through_600"] == middle["counts_through_600"] == last["counts_through_600"] and
              first["step601_view"] == middle["step601_view"] == last["step601_view"] and
              first["indices_sha256"] == middle["indices_sha256"] != last["indices_sha256"],
              "Mismatched view exposure or camera-order treatment")
        for name, (control_arm, treatment_arm, *_) in CONTRASTS.items():
            control, treatment = arms[control_arm], arms[treatment_arm]
            baseline, changed = [r["curve"][-1] for r in (control, treatment)]
            budget = min(baseline["observed_seconds"], changed["observed_seconds"])
            a, b = latest(control, budget), latest(treatment, budget)
            contrasts[name].append(dict(
                seed=seed, control_continuation=control["continuation_pass"],
                treatment_continuation=treatment["continuation_pass"],
                endpoint_psnr_delta=changed["metrics"]["psnr"] - baseline["metrics"]["psnr"],
                endpoint_ssim_delta=changed["metrics"]["ssim"] - baseline["metrics"]["ssim"],
                elapsed_ratio=treatment["elapsed_seconds"] / control["elapsed_seconds"], common_seconds=budget,
                equal_time_psnr_delta=b["psnr"] - a["psnr"], control_at_equal_time=a, treatment_at_equal_time=b,
            ))
    aggregates, gates = {}, {}
    for name, (_, _, min_psnr, min_equal, max_elapsed) in CONTRASTS.items():
        rows = contrasts[name]
        values = dict(
            median_endpoint_psnr_delta=median(r["endpoint_psnr_delta"] for r in rows),
            minimum_endpoint_ssim_delta=min(r["endpoint_ssim_delta"] for r in rows),
            median_elapsed_ratio=median(r["elapsed_ratio"] for r in rows),
            median_equal_time_psnr_delta=median(r["equal_time_psnr_delta"] for r in rows),
        )
        gates[name] = dict(
            recovery=all(r["treatment_continuation"] and (name != "shuffle" or r["control_continuation"]) for r in rows),
            endpoint_psnr=values["median_endpoint_psnr_delta"] >= min_psnr,
            endpoint_ssim=values["minimum_endpoint_ssim_delta"] >= -.005,
            elapsed=values["median_elapsed_ratio"] <= max_elapsed,
            equal_time_psnr=values["median_equal_time_psnr_delta"] >= min_equal,
        )
        aggregates[name] = values
    return dict(contrasts=contrasts, aggregates=aggregates, gates=gates,
                nomination_pass=all(ok for group in gates.values() for ok in group.values()))


def audit(report, inputs_base):
    raw = read(report)
    check(raw["phase"] == "327" and raw["status"] == "PASS" and raw["reused"] == 0 and
          raw["executed_verified"] == len(raw["workers"]) == 9, "Incomplete nine-worker Room matrix")
    directory = report.with_name(report.stem + "_artifacts")
    manifest = raw["manifest"]
    sources = manifest["scripts"]
    check(manifest == read(directory / "manifest.json") and manifest["phase"] == "327" and
          all(digest(HERE.parent / name) == sha for name, sha in sources.items()) and
          sources["../../../../mlx_gs/training/deterministic_shape.py"] == CANDIDATE_SHA and
          sources["phase291_320/phase325_room_metadata_split.json"] == SPLIT_SHA and
          {"run_phase327_room_three_arm.py", "prepare_phase327_room_inputs.py",
           "phase291_320/PHASE327_ROOM_THREE_ARM_CONTRACT.md"} <= sources.keys(), "Frozen source identity differs")
    check(read(directory / "wheel_cache_manifest.json") == read(HERE / "wheels.json"), "Wheel inventory differs")
    lease = raw["lock_events"]
    check([r["event"] for r in lease] == ["acquired", "owner_closed"] and lease[0]["pid"] == lease[1]["pid"],
          "Exclusive GPU lease evidence differs")
    jobs = manifest["jobs"]
    check(len(jobs) == 9 and len({j["inputset_sha256"] for j in jobs}) == 1, "Room matrix or common inputset differs")
    inputset_sha = jobs[0]["inputset_sha256"]
    inputs, train, dev = check_inputs(inputs_base, inputset_sha)
    for block in range(3):
        for i, arm in enumerate(ARMS[block:] + ARMS[:block]):
            verify_job(jobs[3*block+i], block, i, arm, inputs, inputset_sha)
    cells, evidence = {}, []
    for parent, job in zip(raw["workers"], jobs, strict=True):
        result, safe = read_worker(parent, job, directory, manifest, raw, train, dev)
        cells[job["seed"], job["mode"]] = result
        evidence.append(safe)
    result = screen(cells)
    comparable = {
        name: [{k:v for k,v in r.items() if k not in ("control_at_equal_time", "treatment_at_equal_time")} for r in rows]
        for name, rows in result["contrasts"].items()
    }
    check(raw["matrix"] == dict(contrasts=comparable, gates=result["gates"], nomination_pass=result["nomination_pass"]),
          "Recomputed Room screen differs from the supervisor result")
    return dict(
        phase=327, report_sha256=digest(report), checked_source_count=len(sources), inputset_sha256=inputset_sha,
        protocol_sha256=inputs["protocol_sha256"], map_receipt_sha256=inputs["map_receipt_sha256"],
        development_receipt_sha256=inputs["development_receipt_sha256"],
        dependency_inventory_sha256=raw["runtime_dependency_sha256"],
        development_scope=dict(scene="Mip-NeRF 360 Room", training_views=255, development_views=15,
                               sealed_final_views=41, image_size=[256, 192]),
        fresh_workers=len(evidence), reused_workers=0, checked_checkpoint_tensors=sum(
            w["verified_checkpoint_tensors"] for w in evidence),
        screen=result, workers=evidence,
    )


def markdown(evidence):
    result = evidence["screen"]
    workers = evidence["workers"]
    lines = [
        "# Phase 327 Room development screen", "",
        f"All {evidence['fresh_workers']} workers completed 600 training steps. The audit verified "
        f"{evidence['checked_source_count']} source identities and {evidence['checked_checkpoint_tensors']} "
        "stored checkpoint tensors. The 41 final views remain sealed.", "",
        "| Treatment minus control | Median endpoint ΔPSNR | Minimum endpoint ΔSSIM | Median elapsed ratio | Median equal-time ΔPSNR | Gate |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for name, values in result["aggregates"].items():
        control, treatment, *_ = CONTRASTS[name]
        failed = [key for key, passed in result["gates"][name].items() if not passed]
        disposition = "Pass" if not failed else "Fail (" + ", ".join(failed) + ")"
        lines.append(
            f"| {treatment} minus {control} | {values['median_endpoint_psnr_delta']:+.4f} dB | "
            f"{values['minimum_endpoint_ssim_delta']:+.5f} | {values['median_elapsed_ratio']:.4f} | "
            f"{values['median_equal_time_psnr_delta']:+.4f} dB | {disposition} |"
        )
    lines.extend(["", "| Seed | Contrast | Common observed time | Control step | Treatment step | Equal-time ΔPSNR |",
                  "|---:|---|---:|---:|---:|---:|"])
    for name, rows in result["contrasts"].items():
        for row in rows:
            lines.append(
                f"| {row['seed']} | {name} | {row['common_seconds']:.3f} s | "
                f"{row['control_at_equal_time']['step']} | {row['treatment_at_equal_time']['step']} | "
                f"{row['equal_time_psnr_delta']:+.4f} dB |"
            )
    lines.extend(["", "Recovery outcomes are measured at step 601. Cross-arm comparisons use authenticated "
                  "initialization, 255 matched training views and the 15-view development cohort.", ""])
    for arm in ARMS:
        group = [w for w in workers if w["mode"] == arm]
        failed = [str(w["seed"]) for w in group if not w["continuation_pass"]]
        outcome = f"{len(group)-len(failed)}/{len(group)} passed"
        if failed:
            outcome += f". Failed seeds {', '.join(failed)}"
        lines.append(f"- {arm} {outcome}.")
    peak_gpu = max(max(w["admitted_gpu_pct"]) for w in workers)
    space = min(w["resource"]["min_free_pct"] for w in workers)
    cache = max(w["resource"]["max_live_cache"] for w in workers) / 2**20
    lines += [
        "",
        f"Peak admitted GPU utilization was {peak_gpu}%, minimum sampled free memory was {space}%, "
        f"and peak observed live-plus-cache allocation was {cache:.2f} MiB.",
        "",
        ("The combined candidate passed nomination for separate final-view evaluation."
         if result["nomination_pass"] else
         "The combined candidate missed at least one nomination gate. The filename-order reference remains selected."),
        "",
        f"Supervisor receipt SHA-256 {evidence['report_sha256']}.",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("--inputs", required=True, type=Path)
    parser.add_argument("--markdown", action="store_true")
    args = parser.parse_args()
    evidence = audit(args.report, args.inputs)
    print(markdown(evidence) if args.markdown else json.dumps(evidence, indent=2, allow_nan=False))
