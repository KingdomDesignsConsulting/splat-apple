"""Read retained checkpoint and preview evidence without importing MLX."""

import argparse
from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
sys.path.insert(0, str(ROOT))

from audit_phase323_independent_resume import check, digest, read
from audit_phase332_kitchen_archive_replay import gate
from mlx_gs.training import gradient_reference as oracle
from mlx_gs.training import practical_checkpoint as codec
from mlx_gs.training.keyfix_identity import checkpoint_identity

CORRECTED_TREE = "eb9d459bbf6791c409c90b0af83018a61b6ed402"
CAPACITY_TREE = "e7d1dfbf5def5690f9844f09887795ad667b4616"
MODES = ("reference", "before-edit", "resumed", "preview")


def same_arrays(a, b):
    return a.keys() == b.keys() and len(a) == 19 and all(
        a[k].shape == b[k].shape and a[k].dtype == b[k].dtype and a[k].tobytes() == b[k].tobytes()
        for k in a
    )


def covered_source(manifest, tree):
    for name, expected in manifest["scripts"].items():
        relative_path = (HERE.parent / name).resolve().relative_to(ROOT)
        blob = subprocess.check_output(
            ["git", "--no-replace-objects", "show", f"{tree}:{relative_path.as_posix()}"], cwd=ROOT
        )
        check(sha256(blob).hexdigest() == expected, f"Frozen source bytes differ: {relative_path}")


def campaign(path, phase, tree, count):
    raw = read(path)
    folder = path.with_name(path.stem + "_artifacts")
    manifest, locks = raw["manifest"], raw["lock_events"]
    check(raw["status"] == "PASS" and raw["phase"] == manifest["phase"] == phase
          and raw["reused"] == 0 and raw["executed_verified"] == len(raw["workers"]) == count
          and manifest == read(folder / "manifest.json")
          and read(folder / "wheel_cache_manifest.json") == read(HERE / "wheels.json")
          and [row["event"] for row in locks] == ["acquired", "owner_closed"]
          and locks[0]["pid"] == locks[1]["pid"], "Campaign source or lease provenance differs")
    covered_source(manifest, tree)
    matrix_rows = raw["matrix"]["rows"]
    prior = datetime.fromisoformat(locks[0]["utc"])
    children, wrappers, levels, rows = set(), set(), [], []
    for index, (entry, job) in enumerate(zip(raw["workers"], manifest["jobs"], strict=True)):
        prefix = folder / entry["name"]
        record_path, marker_path = prefix.with_suffix(".json"), prefix.with_suffix(".checkpoint.json")
        record, marker = read(record_path), read(marker_path)
        result = record["result"]
        output = prefix.with_suffix(".private")
        receipt = read(output / "receipt.json")
        check(entry["result"] == record and entry["checkpoint"] == marker
              and record["job"] == marker["job"] == job
              and job["mode"] == MODES[index % 4] and job["gpu_ceiling"] == 15
              and marker["manifest"] == manifest and record["status"] == receipt["status"] == "PASS"
              and record["dependency_inventory_sha"] == raw["runtime_dependency_sha256"]
              and marker["returncode"] == result["returncode"] == 0 and result["lease_inherited"]
              and Path(marker["original"]).resolve() == folder.resolve()
              and marker["report_sha"] == digest(record_path) and marker["log_sha"] == digest(prefix.with_suffix(".log"))
              and result == matrix_rows[index if phase == "345" else job["mode"]], "Worker or child evidence differs")
        hashes = dict(receipt_sha256=digest(output / "receipt.json"),
                      stdout_sha256=digest(prefix.with_suffix(".stdout.json")),
                      stderr_sha256=digest(prefix.with_suffix(".stderr.log")))
        check(receipt == read(prefix.with_suffix(".stdout.json"))
              and all(result[k] == record["output_checksums"][k] == v for k, v in hashes.items()),
              "Actual child receipt or log digests differ")
        levels.extend(gate(marker))
        begin = datetime.fromisoformat(marker["gate"]["confirmations"][0]["utc"])
        end = datetime.fromisoformat(marker["completed_utc"])
        check(prior < begin < end and result["rss_bytes"] > 0 and result["wall_seconds"] > 0,
              "Native child time or memory evidence differs")
        prior = end
        children.add(result["cli_pid"])
        wrappers.add(result["worker_pid"])
        rows.append((output, receipt, job))
    check(len(children) == len(wrappers) == count and not children & wrappers
          and prior <= datetime.fromisoformat(locks[1]["utc"]) and max(levels) == raw["peak_admitted_pct"],
          "Fresh process evidence or peak GPU admission differs")
    return raw, rows, dict(report_sha256=digest(path), source_git_tree=tree,
                           verified_source_files=len(manifest["scripts"]), fresh_cli_children=count,
                           peak_admitted_gpu_pct=max(levels), all_gate_readings_pct=levels)


def load_training(output, receipt, identity):
    model = output / "model.splat"
    preview = output / "preview.json"
    header, arrays = codec.load(model, identity)
    details = read(preview)
    check(header["steps"] == receipt["step"] and header["population"] == receipt["population"]
          and digest(model) == receipt["checkpoint_sha256"] == details["checkpoint_sha256"]
          and digest(preview) == receipt["preview_descriptor_sha256"]
          and header["runtime"]["seed"] == receipt["seed"] and len(arrays) == 19,
          "Checkpoint envelope or preview descriptor differs")
    return model, header, arrays


def common_case(rows, descriptor, start, end, size, events):
    first, prefix, resumed, rendered = rows
    sampler = descriptor["sampler_order"]
    identity = resumed[1]["identity"]
    loaded = [load_training(output, receipt, identity) for output, receipt, _ in rows[:3]]
    for (output, receipt, job), (_, header, _), (before, after) in zip(
            rows[:3], loaded, ((0, end), (0, start), (start, end)), strict=True):
        check(receipt["identity"] == identity and receipt["start_step"] == before and receipt["step"] == after
              and receipt["view_indices"] == [sampler[i % len(sampler)] for i in range(before, after)]
              and receipt["events"] == [x for x in events if before < x["step"] <= after]
              and header["runtime"]["sampler_order"] == sampler,
              "Sampler sequence or scheduled edit differs")
    check(resumed[1]["resume_sha256"] == prefix[1]["checkpoint_sha256"]
          and loaded[0][0].read_bytes() == loaded[2][0].read_bytes() and loaded[0][1] == loaded[2][1]
          and same_arrays(loaded[0][2], loaded[2][2])
          and all(first[1][k] == resumed[1][k] for k in
                  ("last_loss", "preview_descriptor_sha256", "preview_frame_sha256")),
          "Resumed checkpoint, tensors or preview failed exact comparison")
    output, receipt, _ = rendered
    image_file = output / "preview.png"
    with Image.open(image_file) as picture:
        check(picture.size == tuple(size) and picture.mode == "RGB", "Unexpected decoded preview shape")
        pixels = np.array(picture)
    check(digest(image_file) == receipt["png_sha256"]
          and receipt["checkpoint_sha256"] == resumed[1]["checkpoint_sha256"]
          and receipt["descriptor_sha256"] == resumed[1]["preview_descriptor_sha256"]
          and receipt["frame_sha256"] == resumed[1]["preview_frame_sha256"]
          and receipt["role"] == "train", "External preview content or provenance differs")
    record = dict(exact_checkpoint=True, exact_tensors=19, exact_checkpoint_sha256=digest(loaded[2][0]),
                  endpoint=end, scheduled_events=events, decoded_png_sha256=sha256(pixels.tobytes()).hexdigest(),
                  png_sha256=digest(image_file), preview_interactions=receipt["render"]["interactions"])
    return record, loaded[2], pixels


def spill_oracle(parameters, camera, pixels):
    width, height = camera["size"]
    tile = 16
    values = [parameters["parameter_" + key].astype(np.float64) for key in codec.FIELDS]
    pose = np.asarray(camera["w2c"], dtype=np.float64)
    means, conic, opacity, colors = oracle.project(values, pose, camera["intrinsics"])
    depths = (values[0] @ pose[:3, :3].T + pose[:3, 3])[:, 2]
    radii = np.ceil(3 * np.sqrt(np.linalg.eigvalsh(np.linalg.inv(conic))[:, 1])).clip(0, 1000)
    cols, rows = (width + tile - 1) // tile, (height + tile - 1) // tile
    point_ids, tile_ids = [], []
    for i, ((x, y), radius) in enumerate(zip(means, radii, strict=True)):
        if depths[i] <= .01:
            continue
        left, right = np.floor(np.array([x - radius, x + radius]) / tile).astype(int).clip(0, cols - 1)
        top, bottom = np.floor(np.array([y - radius, y + radius]) / tile).astype(int).clip(0, rows - 1)
        for ty in range(top, bottom + 1):
            for tx in range(left, right + 1):
                point_ids.append(i)
                tile_ids.append(ty * cols + tx)
    source = np.asarray(point_ids)
    tiles = np.asarray(tile_ids)
    offsets = np.r_[0, np.cumsum(np.bincount(tiles, minlength=rows * cols))]
    correct = source[np.lexsort((np.arange(source.size), depths[source], tiles))]
    z = depths.astype(np.float32)
    bins = ((z[source] - z.min()) / (z.max() - z.min() + np.float32(1e-6))
            * np.float32(0xffffffff)).astype(np.uint64)
    legacy = source[np.argsort((tiles.astype(np.uint64) << np.uint64(32)) | bins, kind="stable")]
    inputs = means, conic, opacity, colors, np.zeros(3)
    true_rgb = oracle.render(inputs, correct, offsets, height, width, tile)
    wrong_rgb = oracle.render(inputs, legacy, offsets, height, width, tile)
    expected = (true_rgb.clip(0, 1) * 255).astype(np.uint8)
    wrong = (wrong_rgb.clip(0, 1) * 255).astype(np.uint8)
    diff = int(np.max(np.abs(pixels.astype(int) - expected)))
    legacy_diff = int(np.max(np.abs(pixels.astype(int) - wrong)))
    check(int(bins.max()) == 2**32 and not np.array_equal(correct, legacy)
          and diff <= 1 and legacy_diff >= 50 and source.size == 128,
          "Retained synthetic PNG does not certify corrected depth ordering")
    return dict(upper_legacy_depth_bin=int(bins.max()), interactions=int(source.size),
                oracle_decoded_max_code_error=diff, legacy_decoded_max_code_error=legacy_diff,
                oracle_changed_channel_count=int(np.count_nonzero(expected != wrong)))


def corrected(args):
    raw, rows, evidence = campaign(args.report, "345", CORRECTED_TREE, 8)
    preflight = read(args.fixtures.parent / "preflight.json")
    prior_receipt = read(HERE / "phase342_streamed_benchmark_readback.json")
    previous = args.phase342.with_name(args.phase342.stem + "_artifacts")
    old_model = previous / "real_streamed-640_4096x640x480_0_reference.private/model.splat"
    old_png = previous / "real_streamed-640_4096x640x480_3_preview.private/preview.png"
    check(digest(args.phase342) == prior_receipt["report_sha256"]
          and digest(old_model) == prior_receipt["endpoint_sha256"]
          and digest(old_png) == prior_receipt["public_png_sha256"]
          and preflight["status"] == "PASS" and preflight["jobs"] == raw["manifest"]["jobs"]
          and raw["matrix"]["dev_reads"] == raw["matrix"]["final_reads"] == 0,
          "Archived comparison or CPU fixture evidence differs")

    verified = {}
    for i, (name, start, end, count, dimensions, events) in enumerate((
            ("kitchen", 119, 121, 255, [640, 480], [prior_receipt["population_edit"]]),
            ("spill", 1, 2, 2, [32, 16], []))):
        subset = rows[4*i:4*(i+1)]
        path = args.fixtures / f"{name}-v3.json"
        descriptor, descriptor_sha = read(path), digest(path)
        expected_identity = checkpoint_identity(descriptor_sha)
        cpu = preflight["validation"][name]
        check(descriptor["version"] == 3 and descriptor["size"] == dimensions
              and len(descriptor["views"]) == count and all(v["role"] == "train" for v in descriptor["views"])
              and cpu["identity"] == expected_identity and cpu["target_validation"] == "all_views"
              and cpu["training_views"] == count
              and all(job["descriptor_sha256"] == descriptor_sha and r["identity"] == expected_identity
                      for _, r, job in subset), "Corrected backend identity or training-only source differs")
        case, (_, header, arrays), pixels = common_case(subset, descriptor, start, end, dimensions, events)
        rendered = subset[3][1]
        preview_descriptor = read(subset[2][0] / "preview.json")
        check(rendered["renderer"] == preview_descriptor["renderer"] == "bounded-sh0-keyfix-v2"
              and rendered["version"] == preview_descriptor["version"] == 2,
              "Public renderer did not use corrected tile planning")
        if name == "kitchen":
            archived_descriptor = read(HERE / "phase341_streamed_fixture_readback.json")
            old_header, old_arrays = codec.load(old_model, archived_descriptor["descriptor_sha256"])
            check(dict(old_header, identity=expected_identity) == header and same_arrays(old_arrays, arrays)
                  and case["png_sha256"] == digest(old_png) and rendered["frame_sha256"] ==
                  read(old_png.with_name("receipt.json"))["frame_sha256"], "Corrected Kitchen differs from original native output")
            with Image.open(old_png) as older:
                check(np.array_equal(pixels, np.array(older)), "Kitchen PNG decoded bytes differ")
            case["legacy_parity_tensors"] = 19
            case["legacy_png_exact"] = True
        else:
            case.update(spill_oracle(arrays, preview_descriptor["camera"], pixels))
        verified[name] = case
    return dict(phase=345, status="VERIFIED", **evidence, cases=verified)


def capacity(args):
    phase = args.phase
    start, end, density, dimensions = ((239, 241, 4096, [704, 528]) if phase == "346"
                                        else (119, 121, 6144, [336, 252]))
    raw, rows, evidence = campaign(args.report, phase, CAPACITY_TREE, 4)
    stamp = read(HERE / f"phase{phase}_kitchen_capacity_fixture_readback.json")
    descriptor_path = args.fixtures / "descriptor.json"
    descriptor = read(descriptor_path)
    descriptor_sha = digest(descriptor_path)
    fixture_sha = digest(args.fixtures / "receipt.json")
    mode = raw["matrix"]
    check(descriptor_sha == stamp["descriptor_sha256"] and fixture_sha == stamp["fixture_receipt_sha256"]
          and descriptor["size"] == dimensions
          and len(descriptor["views"]) == 255 and all(v["role"] == "train" for v in descriptor["views"])
          and all(job["fixture_receipt_sha256"] == fixture_sha and job["descriptor_sha256"] == descriptor_sha
                  and job["initial_population"] == density for _, _, job in rows)
          and mode["source_image_reads"] == mode["dev_reads"] == mode["final_reads"] == 0,
          "Capacity data, source identities or role isolation differ")
    events = rows[0][1]["events"]
    expected_steps = [120, 240] if phase == "346" else [120]
    check([e["step"] for e in events] == expected_steps and
          all(e["cloned"] > 0 and e["split"] > 0 and e["pruned"] == 128
              and e["after"] == e["before"] + e["cloned"] + e["split"] - e["pruned"] == density
              for e in events), "Capacity edit population arithmetic differs")
    case, (_, header, _), _ = common_case(rows, descriptor, start, end, dimensions, events)
    peak_rss = max(row["rss_bytes"] for row in mode["rows"].values())
    update_rate = end / rows[0][1]["training_seconds"]
    samples = rows[3][1]["render"]["memory"]
    check(header["runtime"]["edits"] == len(events) and peak_rss == mode["max_process_rss_bytes"]
          and update_rate == mode["reference_updates_per_second"]
          and case["decoded_png_sha256"] == mode["rows"]["preview"]["decoded_rgb_sha256"]
          and case["preview_interactions"] <= 2_000_000
          and samples["active_bytes"] + samples["cache_bytes"] <= 13 * 2**30,
          "Capacity resource or endpoint checks differ")
    return dict(phase=int(phase), status="VERIFIED", **evidence, **case, initial_population=density,
                dimensions=dimensions, peak_process_rss_bytes=peak_rss, reference_updates_per_second=update_rate,
                preview_peak_mlx_bytes=samples["peak_bytes"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", required=True, choices=("345", "346", "347"))
    parser.add_argument("--report", required=True, type=Path)
    parser.add_argument("--fixtures", required=True, type=Path)
    parser.add_argument("--phase342", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    options = parser.parse_args()
    if options.phase == "345" and options.phase342 is None:
        parser.error("--phase342 is required for the corrected workflow audit")
    result = corrected(options) if options.phase == "345" else capacity(options)
    with options.out.open("x") as stream:
        stream.write(json.dumps(result, indent=2, sort_keys=True) + "\n")
