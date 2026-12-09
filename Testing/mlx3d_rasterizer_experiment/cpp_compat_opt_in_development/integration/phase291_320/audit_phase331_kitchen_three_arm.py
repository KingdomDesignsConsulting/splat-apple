"""Recompute the Kitchen screen from private receipts without reading pixels."""

import argparse
import json
import math
from pathlib import Path

import numpy as np

from mlx_gs.training import practical_checkpoint
from audit_phase323_independent_resume import admitted, check, digest, read
from audit_phase324_independent_schedule import CANDIDATE_SHA, SEEDS, first_observed, state_sha
from audit_phase327_room_three_arm import ARMS, CHECKSUMS, CONTRASTS, check_endpoint, cloud_sha, raw_hash, screen

HERE = Path(__file__).resolve().parent
SPLIT = HERE / "phase328_kitchen_metadata_split.json"
SPLIT_SHA = "9852514bfa8cad69bd78e760749eda4ad20c894e4d650803c0d8afa38f94fdaa"


def check_inputs(base, inputset_sha):
    path = base / "receipt.json"
    protocol_path = base / "protocol.json"
    prep, protocol = map(read, (path, protocol_path))
    check(digest(path) == inputset_sha and prep["status"] == "PASS" and prep["phase"] == 331 and
          prep["final_reads"] == 0 and digest(protocol_path) == prep["protocol_sha256"] and
          prep["split_sha256"] == protocol["split_sha256"] == digest(SPLIT) == SPLIT_SHA,
          "Prepared inputset or Kitchen split differs")
    expected = {r["name"]: r["role"] for r in read(SPLIT)["views"]}
    views = protocol["views"]
    check(len(views) == 279 and {r["name"]: r["role"] for r in views} == expected
          and all(set(r) == {"name", "role"} for r in views if r["role"] == "final"),
          "Kitchen protocol roles or sealed metadata differ")
    train, dev, final = [sorted(name for name, value in expected.items() if role == value)
                         for role in ("train", "dev", "final")]
    check((len(train), len(dev), len(final)) == (255, 12, 12), "Unexpected Kitchen split sizes")
    check(prep["map_sha256"] == protocol["map_sha256"] and
          set(prep["map_sha256"]) == {"cameras.bin", "images.bin", "points3D.bin"} and
          all(raw_hash(h) for h in prep["map_sha256"].values()) and
          all(raw_hash(prep[k]) and prep[k] == protocol[k] for k in
              ("map_receipt_sha256", "development_receipt_sha256")),
          "Kitchen map and development provenance is unbound")
    check(set(prep["bundles"]) == set(map(str, SEEDS)), "Unexpected seed bundles")
    for seed in SEEDS:
        folder = base / f"seed-{seed}"
        receipt, initial = folder / "receipt.json", folder / "initial_state.npz"
        record, pins = read(receipt), prep["bundles"][str(seed)]
        check(digest(receipt) == pins["receipt_sha256"] and
              digest(initial) == record["initial_state_sha256"] == pins["initial_state_sha256"] and
              record["protocol_sha256"] == prep["protocol_sha256"] and record["map_sha256"] == prep["map_sha256"] and
              record["seed"] == seed and record["camera_order"] == train+dev and record["final_reads"] == 0 and
              (record["selected"], record["train"], record["dev"], record["size"]) == (4096, 255, 12, [256, 192]),
              "Kitchen seed preparation changed")
        with np.load(initial, allow_pickle=False) as arrays:
            check(cloud_sha(arrays) == pins["cloud_sha256"], "Kitchen initialization landmark digest differs")
    return prep, train, dev


def expected_jobs(prep, inputset_sha):
    return [
        dict(stage="331", kind="real", workload="kitchen", density="4096x256x192", block=block, mode=arm,
             position=position, seed=seed, steps=600, gpu_ceiling=35, protocol_sha256=prep["protocol_sha256"],
             inputset_sha256=inputset_sha, input_receipt_sha256=prep["bundles"][str(seed)]["receipt_sha256"],
             init_sha256=prep["bundles"][str(seed)]["initial_state_sha256"],
             cloud_sha256=prep["bundles"][str(seed)]["cloud_sha256"])
        for block, seed in enumerate(SEEDS)
        for position, arm in enumerate(ARMS[block:] + ARMS[:block])
    ]


def worker(parent, job, directory, manifest, runtime_sha, train, dev):
    name = f'real_kitchen_4096x256x192_{job["block"]}_{job["mode"]}'
    check(parent["name"] == name and not parent.get("reused_from"), "Unexpected or reused worker")
    path = directory / (name + ".json")
    marker_path, endpoint_path, log = [path.with_suffix(ext) for ext in
                                      (".checkpoint.json", ".endpoint.json", ".log")]
    record, marker, endpoint = map(read, (path, marker_path, endpoint_path))
    check(parent["result"] == record and parent["checkpoint"] == marker and
          record["job"] == marker["job"] == job and marker["manifest"] == manifest and
          marker["returncode"] == 0 and record["status"] == "PASS" and
          record["dependency_inventory_sha"] == runtime_sha and digest(path) == marker["report_sha"] and
          digest(log) == marker["log_sha"], "Worker receipt or dependency identity differs")
    result = record["result"]
    continuation = result["continuation_pass"]
    check(type(continuation) is bool, "Missing continuation disposition")
    expected = CHECKSUMS if continuation else CHECKSUMS[:2]
    check(set(record["output_checksums"]) == set(expected) and
          all(raw_hash(result[k]) and record["output_checksums"][k] == result[k] for k in expected),
          "Continuation checksum evidence differs")
    deltas = result.get("continuation_max_deltas", [])
    if continuation:
        check(len(deltas) == 24 and all(math.isfinite(d) and d >= 0 for d in deltas),
              "Successful continuation evidence is incomplete")
    else:
        check("continuation_max_deltas" not in result and "step601_state_sha256" not in result and
              "AssertionError" in log.read_text(), "Failed continuation lacks original assertion evidence")
    checkpoint = Path(marker["original"]) / (name + ".private.splat")
    check(checkpoint.resolve(strict=True) == path.with_suffix(".private.splat").resolve(strict=True) and
          digest(checkpoint) == result["checkpoint_sha256"], "Private checkpoint differs")
    header, arrays = practical_checkpoint.load(checkpoint, result["identity"])
    check(header["steps"] == 600 and header["runtime"]["seed"] == job["seed"] and
          header["runtime"]["policy"] == dict(interval=120, growth=128, min_points=128, max_points=6144,
                                               prune_opacity=.02, split_scale=.075) and
          header["population"] == result["steps"][-1]["population"] and
          128 <= header["population"] <= 6144 and state_sha(arrays) == result["step600_state_sha256"],
          "Authenticated checkpoint state or policy differs")
    # The raw endpoint is committed before reloading the checkpoint. The
    # frozen loop appends one post-restore sample only to a successful receipt.
    before, samples = endpoint["resource_samples"], result["resource_samples"]
    stages = ["start", "targets_loaded", *range(60, 601, 60), "checkpoint"]
    expected_stages = stages + (["restored"] if continuation else [])
    check([r["stage"] for r in before] == stages and [r["stage"] for r in samples] == expected_stages
          and samples[:len(before)] == before, "Endpoint resource sample lineage differs")
    memory = check_endpoint(dict(endpoint, resource_samples=samples), result, job, train, dev, header)
    row = dict(
        seed=job["seed"], mode=job["mode"], worker_sha256=digest(path), marker_sha256=digest(marker_path),
        endpoint_sha256=digest(endpoint_path), log_sha256=digest(log), admitted_gpu_pct=admitted(marker),
        admitted_free_pct=marker["free_memory_pct"], checkpoint_sha256=result["checkpoint_sha256"],
        confirmed_tensor_count=len(arrays), continuation_pass=continuation,
        max_continuation_delta=max(deltas, default=None), elapsed_seconds=result["elapsed_seconds"],
        development_endpoint={k: result["curve"][-1]["metrics"][k] for k in ("psnr", "ssim")},
        first_observed={key: first_observed(result, metric, threshold) for key, metric, threshold in
                        (("psnr_14", "psnr", 14), ("psnr_16", "psnr", 16), ("ssim_040", "ssim", .40))},
        resource=memory,
    )
    return result, row


def audit(path, inputs):
    raw = read(path)
    check(raw["phase"] == "331" and raw["status"] == "PASS" and raw["reused"] == 0 and
          raw["executed_verified"] == len(raw["workers"]) == 9, "Incomplete nine-worker Kitchen matrix")
    directory = path.with_name(path.stem + "_artifacts")
    manifest = raw["manifest"]
    sources = manifest["scripts"]
    check(manifest == read(directory / "manifest.json") and manifest["phase"] == "331" and
          all(digest(HERE.parent / name) == expected for name, expected in sources.items()) and
          sources["../../../../mlx_gs/training/deterministic_shape.py"] == CANDIDATE_SHA and
          sources["phase291_320/phase328_kitchen_metadata_split.json"] == SPLIT_SHA and
          {"run_phase331_kitchen_three_arm.py", "run_phase327_room_three_arm.py",
           "phase291_320/PHASE331_KITCHEN_THREE_ARM_CONTRACT.md"} <= sources.keys(),
          "Kitchen source identity differs")
    check(read(directory / "wheel_cache_manifest.json") == read(HERE / "wheels.json"), "Wheel inventory differs")
    lease = raw["lock_events"]
    check([r["event"] for r in lease] == ["acquired", "owner_closed"] and lease[0]["pid"] == lease[1]["pid"],
          "Exclusive GPU lease evidence differs")
    jobs = manifest["jobs"]
    check(len(jobs) == 9 and len({j["inputset_sha256"] for j in jobs}) == 1, "Invalid Kitchen job or inputset count")
    inputset_sha = jobs[0]["inputset_sha256"]
    prep, train, dev = check_inputs(inputs, inputset_sha)
    check(jobs == expected_jobs(prep, inputset_sha), "Kitchen manifest or counterbalance differs")
    cells, receipts = {}, []
    for parent, job in zip(raw["workers"], jobs, strict=True):
        result, evidence = worker(parent, job, directory, manifest, raw["runtime_dependency_sha256"], train, dev)
        cells[job["seed"], job["mode"]] = result
        receipts.append(evidence)
    result = screen(cells)
    published = {
        name: [{k:v for k,v in r.items() if k not in ("control_at_equal_time", "treatment_at_equal_time")} for r in rows]
        for name, rows in result["contrasts"].items()
    }
    check(raw["matrix"] == dict(contrasts=published, gates=result["gates"], nomination_pass=result["nomination_pass"]),
          "Independently recomputed Kitchen screen differs")
    return dict(
        phase=331, report_sha256=digest(path), checked_source_count=len(sources), inputset_sha256=inputset_sha,
        protocol_sha256=prep["protocol_sha256"], map_receipt_sha256=prep["map_receipt_sha256"],
        development_receipt_sha256=prep["development_receipt_sha256"], fresh_workers=len(receipts),
        development_scope=dict(scene="Mip-NeRF 360 Kitchen", train=255, dev=12, sealed_final=12, size=[256, 192]),
        checked_checkpoint_tensors=sum(r["confirmed_tensor_count"] for r in receipts),
        screen=result, workers=receipts,
    )


def markdown(evidence):
    result = evidence["screen"]
    lines = [
        "# Phase 331 Kitchen development screen", "",
        f"The {evidence['fresh_workers']} fresh workers trained for 600 steps. Independent readback authenticated "
        f"{evidence['checked_source_count']} source hashes and {evidence['checked_checkpoint_tensors']} stored tensors. "
        "The 12 final views remain sealed.", "",
        "| Contrast | Median endpoint ΔPSNR | Minimum endpoint ΔSSIM | Median elapsed ratio | Median equal-time ΔPSNR |",
        "|---|---:|---:|---:|---:|",
    ]
    for name, m in result["aggregates"].items():
        control, treatment, *_ = CONTRASTS[name]
        lines.append(f"| {treatment} minus {control} | {m['median_endpoint_psnr_delta']:+.4f} dB | "
                     f"{m['minimum_endpoint_ssim_delta']:+.5f} | {m['median_elapsed_ratio']:.4f} | "
                     f"{m['median_equal_time_psnr_delta']:+.4f} dB |")
    lines.extend(["", "| Seed | Contrast | Common observed time | Control step | Treatment step | Equal-time ΔPSNR |",
                  "|---:|---|---:|---:|---:|---:|"])
    for name, rows in result["contrasts"].items():
        for r in rows:
            lines.append(f"| {r['seed']} | {name} | {r['common_seconds']:.3f} s | "
                         f"{r['control_at_equal_time']['step']} | {r['treatment_at_equal_time']['step']} | "
                         f"{r['equal_time_psnr_delta']:+.4f} dB |")
    lines.extend(["", "| Seed | Arm | First observed 14 dB | First observed 16 dB | First observed SSIM 0.40 | Recovery |",
                  "|---:|---|---:|---:|---:|---|"])
    for row in evidence["workers"]:
        def at(key):
            value = row["first_observed"][key]
            return "Unmet" if value is None else f"{value['seconds']:.2f} s (step {value['step']})"
        outcome = "Pass" if row["continuation_pass"] else "Fail"
        lines.append(f"| {row['seed']} | {row['mode']} | {at('psnr_14')} | {at('psnr_16')} | {at('ssim_040')} | {outcome} |")
    lines += [
        "",
        ("The combined candidate passed nomination for separate final-view qualification."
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
