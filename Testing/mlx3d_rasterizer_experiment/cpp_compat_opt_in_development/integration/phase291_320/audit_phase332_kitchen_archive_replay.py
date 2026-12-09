"""Read back exact Kitchen matched-time archives without decoding any image."""

import argparse
from datetime import datetime
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import median

import numpy as np

from mlx_gs.training import practical_checkpoint as codec
from audit_phase323_independent_resume import check, digest, read
from audit_phase327_room_three_arm import check_endpoint
from audit_phase331_kitchen_three_arm import check_inputs, expected_jobs

HERE = Path(__file__).resolve().parent
ARMS = ("original-filename", "derivative-shuffle")
STEPS = tuple(range(60, 601, 60))
POLICY = dict(interval=120, growth=128, min_points=128, max_points=6144, prune_opacity=.02, split_scale=.075)
PARENT_READBACK_SHA = "b87769f88928baa348bf01bb9468d56cbf007e64e02a5515a8ae959b534381fb"
RUNNER_SHA = "3dbd66e7e1a488e5836d8980a9d6406ec2c71a6b3fd235f73eb6984c5d018c97"


def tensor_digest(values):
    h = sha256()
    for value in values:
        data = np.ascontiguousarray(value)
        h.update(repr((data.shape, data.dtype.str)).encode())
        h.update(data.tobytes())
    return h.hexdigest()


def state_digest(arrays, step):
    payload = [arrays["parameter_" + key] for key in codec.FIELDS]
    payload.extend(arrays[prefix + "_" + key] for key in codec.FIELDS for prefix in ("m", "v"))
    payload.extend(np.array(step, dtype=np.uint64) for _ in codec.FIELDS)
    payload.extend(arrays[field] for field in ("ids", "parents", "score", "observations"))
    return tensor_digest(payload)


def gate(marker):
    hardware = marker["gate"]
    samples = hardware["confirmations"]
    utilizations = [row["utilization_pct"] for row in samples]
    check(hardware["ceiling"] == 15 and len(samples) == 2 and samples == hardware["attempts"][-2:]
          and all(row["status"] == "PASS" for row in samples)
          and all(type(level) is int and 0 <= level <= 15 for level in utilizations)
          and (datetime.fromisoformat(samples[1]["utc"]) -
               datetime.fromisoformat(samples[0]["utc"])).total_seconds() >= 2
          and marker["free_memory_pct"] >= 20, "Shared GPU admission evidence differs")
    return utilizations


def archives(path, result, job, inputset):
    records = result["archive"]
    check([r["step"] for r in records] == [0, *STEPS] and
          [r["observed_seconds"] for r in records] == [0, *(r["observed_seconds"] for r in result["curve"])] and
          all(b["observed_seconds"] > a["observed_seconds"] for a, b in zip(records, records[1:])) and
          math.isfinite(result["archive_capture_excluded_seconds"]) and
          result["archive_capture_excluded_seconds"] > 0, "Archive clock evidence differs")
    initial = inputset / f"seed-{job['seed']}" / "initial_state.npz"
    with np.load(initial, allow_pickle=False) as arrays:
        check(records[0]["checkpoint_sha256"] == job["init_sha256"] == digest(initial) and
              records[0]["state_sha256"] == tensor_digest(arrays[key] for key in codec.FIELDS),
              "Step-zero parameter bytes differ")
    count = 0
    for row in records[1:]:
        step = row["step"]
        checkpoint = path.with_suffix(f".step{step}.private.splat")
        check(checkpoint.is_file() and not checkpoint.is_symlink() and digest(checkpoint) == row["checkpoint_sha256"],
              "Archived checkpoint changed")
        header, arrays = codec.load(checkpoint, result["identity"])
        check(header["steps"] == step and header["population"] == result["steps"][step - 1]["population"] and
              header["runtime"]["seed"] == job["seed"] and header["runtime"]["policy"] == POLICY and
              header["runtime"]["sampler_order"] == result["sampler"]["indices"] and
              header["runtime"]["edits"] == sum(event["step"] <= step for event in result["events"]) and
              state_digest(arrays, step) == row["state_sha256"], "Archived checkpoint state differs")
        count += len(arrays)
    check(records[-1]["checkpoint_sha256"] == result["checkpoint_sha256"] == digest(path.with_suffix(".private.splat")) and
          records[-1]["state_sha256"] == result["step600_state_sha256"], "Endpoint checkpoint lineage differs")
    return records, header, count


def observed_selection(records, result, budget):
    choice = max((r for r in records if r["observed_seconds"] <= budget), key=lambda r: r["step"])
    metrics = result["initial"] if not choice["step"] else next(
        row["metrics"] for row in result["curve"] if row["step"] == choice["step"])
    return dict(choice, development={key: metrics[key] for key in ("psnr", "ssim")})


def audit(path, parent_path, inputset):
    parent_readback = HERE / "phase331_kitchen_three_arm_readback.json"
    check(digest(parent_readback) == PARENT_READBACK_SHA, "Frozen Phase 331 readback differs")
    prior = read(parent_readback)
    check(digest(parent_path) == prior["report_sha256"], "Original supervisor bytes differ")
    original = { (r["result"]["job"]["seed"], r["result"]["job"]["mode"]): r
                 for r in read(parent_path)["workers"] }
    raw = read(path)
    directory = path.with_name(path.stem + "_artifacts").resolve(strict=True)
    manifest = raw["manifest"]
    check(raw["status"] == "PASS" and raw["phase"] == manifest["phase"] == "332" and
          raw["executed_verified"] == len(raw["workers"]) == 6 and raw["reused"] == 0 and
          manifest == read(directory / "manifest.json") and
          manifest["scripts"]["run_phase332_kitchen_archive_replay.py"] == RUNNER_SHA and
          all(digest(HERE.parent / name) == expected for name, expected in manifest["scripts"].items()),
          "Physical replay is incomplete or source bytes changed")
    lease = raw["lock_events"]
    check([r["event"] for r in lease] == ["acquired", "owner_closed"] and lease[0]["pid"] == lease[1]["pid"]
          and read(directory / "wheel_cache_manifest.json") == read(HERE / "wheels.json"),
          "Isolated lease or dependency evidence differs")

    prep, train, dev = check_inputs(inputset, prior["inputset_sha256"])
    cells, results = {}, []
    budgets = {row["seed"]: row["common_seconds"] for row in prior["screen"]["contrasts"]["combined"]}
    authorized = [j for j in expected_jobs(prep, prior["inputset_sha256"]) if j["mode"] in ARMS]
    for entry, job in zip(raw["workers"], authorized, strict=True):
        seed, arm = job["seed"], job["mode"]
        previous = original[seed, arm]
        original_result = previous["result"]["result"]
        expected_name = f"real_kitchen_4096x256x192_{job['block']}_{arm}"
        worker = directory / (expected_name + ".json")
        marker_path = worker.with_suffix(".checkpoint.json")
        endpoint_path = worker.with_suffix(".endpoint.json")
        marker, receipt, endpoint = map(read, (marker_path, worker, endpoint_path))
        expected_job = dict(job, stage="332", gpu_ceiling=15, phase331_report_sha256=prior["report_sha256"],
                            phase331_worker_sha256=previous["checkpoint"]["report_sha"], budget_seconds=budgets[seed])
        check(expected_name == entry["name"] and previous["result"]["job"] == job and
              receipt["job"] == marker["job"] == expected_job and receipt["status"] == "PASS" and
              receipt == entry["result"] and marker == entry["checkpoint"] and marker["manifest"] == manifest and
              marker["returncode"] == 0 and receipt["dependency_inventory_sha"] == raw["runtime_dependency_sha256"] and
              marker["report_sha"] == digest(worker) and marker["log_sha"] == digest(worker.with_suffix(".log")) and
              Path(marker["original"]).resolve(strict=True) == directory, "Worker or original lineage differs")
        gpu = gate(marker)
        result = receipt["result"]
        records, header, count = archives(worker, result, job, inputset)
        check(receipt["output_checksums"] == {str(r["step"]): r["checkpoint_sha256"] for r in records} and
              all(result[key] == original_result[key] for key in
                  ("identity", "sampler", "initial", "cloud_sha256", "prepared_arrays_sha256")) and
              result["phase331_endpoint_state_sha256"] == original_result["step600_state_sha256"] and
              result["phase331_worker_sha256"] == expected_job["phase331_worker_sha256"],
              "Replay input or output hashes differ")
        exact = result["step600_state_sha256"] == original_result["step600_state_sha256"]
        deltas = {key: result["curve"][-1]["metrics"][key] - original_result["curve"][-1]["metrics"][key]
                  for key in ("psnr", "ssim")}
        check(result["endpoint_state_exact"] == exact and result["endpoint_diagnostic_delta"] == deltas,
              "Original endpoint diagnostic differs")
        continued = result["continuation_pass"]
        continuation_deltas = result.get("continuation_max_deltas", [])
        check(type(continued) is bool and (len(continuation_deltas) == 24 if continued else
              "AssertionError" in worker.with_suffix(".log").read_text()) and
              all(math.isfinite(delta) and delta >= 0 for delta in continuation_deltas), "Continuation evidence differs")
        samples = result["resource_samples"]
        check(samples[:len(endpoint["resource_samples"])] == endpoint["resource_samples"] and
              [r["stage"] for r in samples] == ["start", "targets_loaded", *STEPS, "checkpoint",
                                               *(["restored"] if continued else [])], "Resource sample lineage differs")
        resource = check_endpoint(dict(endpoint, resource_samples=samples), result, job, train, dev, header)
        cell = dict(seed=seed, arm=arm, worker_sha256=digest(worker), marker_sha256=digest(marker_path),
                    archive_tensor_count=count, gpu_admission_pct=gpu, resource=resource,
                    same_run_continuation=continued, max_continuation_delta=max(continuation_deltas, default=None),
                    phase331_endpoint_exact=exact, phase331_endpoint_delta=deltas,
                    elapsed_seconds=result["elapsed_seconds"],
                    capture_excluded_seconds=result["archive_capture_excluded_seconds"],
                    selected=observed_selection(records, result, budgets[seed]))
        cells[seed, arm] = cell
        results.append(cell)
    check(manifest["jobs"] == [row["result"]["job"] for row in raw["workers"]],
          "Matrix ordering differs from manifest")
    pairs = []
    for seed, budget in sorted(budgets.items()):
        base, candidate = (cells[seed, mode] for mode in ARMS)
        selections = {row["arm"]: row["selected"] for row in (base, candidate)}
        delta = candidate["selected"]["development"]["psnr"] - base["selected"]["development"]["psnr"]
        pairs.append(dict(seed=seed, budget_seconds=budget, arms=selections, development_psnr_delta=delta,
                          elapsed_ratio=candidate["elapsed_seconds"] / base["elapsed_seconds"]))
    ratio = median(row["elapsed_ratio"] for row in pairs)
    quality = median(row["development_psnr_delta"] for row in pairs)
    gates = dict(complete_matched_archives=True, same_run_continuation=all(c["same_run_continuation"] for c in results),
                 combined_endpoint_exact=all(c["phase331_endpoint_exact"] for c in results if c["arm"] == ARMS[1]),
                 elapsed=ratio <= 1.05)
    check(raw["matrix"] == dict(pairs=pairs, median_elapsed_ratio=ratio, gates=gates,
                                median_development_equal_time_psnr_delta=quality), "Supervisor selection differs")
    return dict(phase=332, status="PASS", phase331_report_sha256=prior["report_sha256"], report_sha256=digest(path),
                verified_source_files=len(manifest["scripts"]), phase331_inputset_sha256=prior["inputset_sha256"],
                verified_checkpoints=len(results)*len(STEPS), scope="training and development replay",
                gates=gates, median_elapsed_ratio=ratio, median_development_equal_time_psnr_delta=quality,
                pairs=pairs, workers=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("--phase331-report", type=Path, required=True)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.report, args.phase331_report, args.inputs)
    with args.out.open("x") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
