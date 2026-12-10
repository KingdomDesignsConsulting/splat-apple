"""Read back Phase 372 exact native alpha and frame evidence independently."""
import argparse
import ast
from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path
import subprocess

import numpy as np


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
SOURCE_TREE = "6222e2778482318be944938cada7c2bb15d13069"
GITHUB = "204ec98ca49948c7fa8e58880274ce7879a65a00"
REPORT = "08c4105b4e422370ecdbb081aa41cd184c4b8923104375bafd462c6b8b180259"
PARENT = "56bf2861fde5862a2bc2ec8d7eb1166ad5d4f278e06b7dd9c539ffc9959f783c"
CASE = {"kitchen": ((640, 480), 880), "room": ((384, 256), 310)}
THRESHOLD = np.float32(1/255)
TILE = 16


def check(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def tensor_sha(array):
    return sha256(array.tobytes()).hexdigest()


def git_source(relative_path):
    return subprocess.check_output(["git", "-C", str(ROOT), "--no-replace-objects", "show",
                                    f"{SOURCE_TREE}:{relative_path}"])


def verify_sources(raw):
    entries = raw["manifest"]["scripts"]
    for name, expected in entries.items():
        relative_path = (HERE.parent / name).resolve().relative_to(ROOT)
        check(sha256(git_source(relative_path)).hexdigest() == expected, f"Frozen source differs: {name}")
    source = ast.parse(git_source("mlx_gs/renderer/projected_metal.py").decode())
    header, = [ast.literal_eval(node.value) for node in source.body if isinstance(node, ast.Assign) and
               any(isinstance(target, ast.Name) and target.id == "HEADER" for target in node.targets)]
    check(sha256(header.encode()).hexdigest() == raw["matrix"]["native_alpha_header_sha256"],
          "Native alpha helper differs from frozen renderer")
    return len(entries)


def native_case(name, raw_case, cpu_case, archive, original):
    check(digest(archive) == raw_case["output_archive_sha256"] and
          digest(original) == raw_case["source_capture_sha256"], "Native archive hash differs")
    (width, height), witness_id = CASE[name]
    columns = (width+TILE-1)//TILE
    with np.load(archive, allow_pickle=False) as measured, np.load(original, allow_pickle=False) as recalled:
        baseline, survivors = (measured[key] for key in ("original_frame", "survivor_frame"))
        check(all(frame.shape == (height, width, 3) and frame.dtype == np.float32 and np.isfinite(frame).all()
                  for frame in (baseline, survivors)), "Invalid native RGB frames")
        ids, offsets = recalled["ids"], recalled["offsets"]
        ids_to_tile = np.repeat(np.arange(len(offsets)-1, dtype=np.int64), np.diff(offsets))
        packed_original = (ids_to_tile << 32) | ids.astype(np.int64)
        check(len(np.unique(packed_original)) == len(packed_original) == cpu_case["raw_cap_charged_interactions"],
              "Captured tile memberships repeat or differ")
        entries, active = measured["entries"], measured["active_controls"]
        check(entries.dtype == np.int32 and active.dtype == np.bool_ and entries.shape == (len(active), 2) and
              tensor_sha(entries) == cpu_case["test_entries_sha256"], "Nominated input archive differs")
        packed = (entries[:, 0].astype(np.int64) << 32) | entries[:, 1].astype(np.int64)
        omitted = np.isin(packed_original, packed[~active])
        protected = np.isin(packed_original, packed[active])
        check(np.array_equal(packed_original[omitted | protected], packed) and
              np.array_equal(protected, recalled["stable_ids"][ids] == witness_id) and
              not np.any(omitted & protected), "Recorded plan changed order or witness membership")
        survivor_offsets = np.r_[np.int32(0), np.cumsum(
            np.bincount(ids_to_tile[~omitted], minlength=len(offsets)-1), dtype=np.int32)]
        digests = dict(omitted_mask_sha256=tensor_sha(omitted), original_ids_sha256=tensor_sha(ids),
                       original_offsets_sha256=tensor_sha(offsets), retained_ids_sha256=tensor_sha(ids[~omitted]),
                       retained_offsets_sha256=tensor_sha(survivor_offsets))
        check(all(cpu_case[key] == raw_case[key] == value for key, value in digests.items()),
              "Original or surviving list hashes differ")
        tiles = entries[:, 0]
        x, y = (tiles % columns)*TILE, (tiles//columns)*TILE
        pixels = np.minimum(TILE, width-x)*np.minimum(TILE, height-y)
        counts, maximum = measured["counts"], measured["maximum_alpha"]
        check(counts.shape == (len(active), 3) and counts.dtype == np.int32 and np.array_equal(pixels, counts[:, 0])
              and np.all(counts[:, 2] == 0) and maximum.dtype == np.float32 and maximum.shape == active.shape
              and np.isfinite(maximum).all() and np.all(maximum[~active] < THRESHOLD) and
              not np.any(counts[~active, 1]) and np.array_equal(counts[active, 1], pixels[active]),
              "Native alpha, integer-pixel or positive-control results differ")
        check(int(pixels[~active].sum()) == cpu_case["proposal_pixels"] and
              int(pixels[active].sum()) == cpu_case["active_control_pixels"] and
              int(omitted.sum()) == cpu_case["proposal_interactions"] and int(protected.sum()) ==
              cpu_case["protected_active_witness_interactions"], "Preflight counts differ from actual data")
        check(baseline.tobytes() == survivors.tobytes() and tensor_sha(baseline) == raw_case["original_frame_sha256"]
              == raw_case["survivor_frame_sha256"], "Native forward bytes differ")
        return dict(
            original_cap_charged_interactions=len(ids), omitted_interactions=int(omitted.sum()),
            audited_proposed_pixels=int(pixels[~active].sum()), active_control_pixels=int(pixels[active].sum()),
            maximum_native_alpha=float(maximum[~active].max()), above_cutoff_proposed_pixels=0,
            exact_native_rgb=True, native_frame_sha256=tensor_sha(baseline),
            source_capture_sha256=digest(original), native_output_archive_sha256=digest(archive),
            original_list_sha256=digests["original_ids_sha256"], survivor_list_sha256=digests["retained_ids_sha256"],
            alpha_probe_seconds=raw_case["alpha_probe_dispatch_and_eval_seconds"],
            original_forward_seconds=raw_case["original_dispatch_eval_and_copy_seconds"],
            survivor_forward_seconds=raw_case["survivor_dispatch_eval_and_copy_seconds"],
        )


def audit(report_path, parent_path):
    check(digest(report_path) == REPORT and digest(parent_path) == PARENT, "Unexpected supervisor report bytes")
    raw = read(report_path)
    folder = report_path.with_name(report_path.stem + "_artifacts")
    before = parent_path.with_name(parent_path.stem + "_artifacts")
    check(raw["phase"] == "372" and raw["status"] == "PASS" and raw["executed_verified"] == 1 and
          raw["reused"] == 0 and [event["event"] for event in raw["lock_events"]] == ["acquired", "owner_closed"] and
          raw["lock_events"][0]["pid"] == raw["lock_events"][-1]["pid"], "Supervisor or lease was not complete")
    saved, = raw["workers"]
    worker, stamp = saved["result"], saved["checkpoint"]
    worker_path = folder / (saved["name"] + ".json")
    check(worker == read(worker_path) and stamp == read(worker_path.with_suffix(".checkpoint.json")) and
          digest(worker_path) == stamp["report_sha"] and digest(worker_path.with_suffix(".log")) == stamp["log_sha"] and
          stamp["manifest"] == raw["manifest"] and stamp["returncode"] == 0 and raw["matrix"] == worker["result"],
          "Worker report, manifest or log binding differs")
    gate = stamp["gate"]["confirmations"]
    samples = [reading["utilization_pct"] for reading in gate]
    first, second = [datetime.fromisoformat(reading["utc"]) for reading in gate]
    check(stamp["gate"]["ceiling"] == 15 and all(0 <= percent <= 15 for percent in samples) and
          all(reading["status"] == "PASS" for reading in gate) and (second-first).total_seconds() >= 2 and
          raw["peak_admitted_pct"] == max(samples) and raw["matrix"]["probe_passed"], "GPU or result gate differs")
    check(all(raw["matrix"][key] == 0 for key in ("source_image_reads", "target_pixel_reads", "dev_reads",
                                                 "final_reads", "optimizer_updates", "production_planner_invocations")),
          "Unexpected work beyond fixed-list forward scope")
    cpu_data = json.loads(git_source(HERE.relative_to(ROOT) / "phase372_cpu_preflight.json"))["cases"]
    scenes = {}
    for name, case in raw["matrix"]["cases"].items():
        output = folder / f"phase372_{name}_alpha_and_frames.npz"
        check(digest(output) == worker["output_checksums"][name], "Native output manifest differs")
        scenes[name] = native_case(name, case, cpu_data[name], output, before / f"phase368_{name}_native.npz")
    resource = [row for case in raw["matrix"]["cases"].values() for row in case["resource_samples"]]
    return dict(phase=372, status="VERIFIED", supervisor_report_sha256=REPORT, phase368_report_sha256=PARENT,
                source_tree=SOURCE_TREE, github_commit=GITHUB, verified_source_files=verify_sources(raw),
                native_alpha_header_sha256=raw["matrix"]["native_alpha_header_sha256"],
                gpu_admission_readings=samples, minimum_free_memory_pct=min(row["free_pct"] for row in resource),
                peak_mlx_allocated_bytes=max(row["allocator"]["peak"] for row in resource),
                maximum_observed_rss_bytes=max(row["allocator"]["rss"] for row in resource),
                training_or_dataset_images_read=0, native_workers=1, cases=scenes)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--report", required=True, type=Path)
    cli.add_argument("--phase368-report", required=True, type=Path)
    cli.add_argument("--out", required=True, type=Path)
    args = cli.parse_args()
    report = audit(args.report, args.phase368_report)
    with args.out.open("x") as file:
        json.dump(report, file, indent=2, sort_keys=True)
        file.write("\n")
