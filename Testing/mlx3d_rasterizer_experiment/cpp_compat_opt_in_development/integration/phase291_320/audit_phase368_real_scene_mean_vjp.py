"""Reopen Phase 368 native lanes and replay the frozen FP64 references on CPU."""
import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import sys

import numpy as np

from audit_phase345_347_process_outputs import check, covered_source, digest, gate, read
from phase368_mean_vjp_reference import (
    FIELDS, PROJECTED, gradient_reference, mean_reference, projected_reference, signed_cotangent, tile_pixels, witness_tiles,
)

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from run_phase368_real_scene_mean_vjp import ROWS, SEED, binding, compare, expected_mask, pack

SOURCE = "7c821399d7db6c838020d9a467d3ebf7c35c5673"
TREE = "bdbb81830b5b9056b3fbc46c9091d9574dc965b7"


def reopen_scene(path, scene, reported):
    spec, choice, _, _, geometry, checkpoint, sampler = binding(scene)
    view, row, stable = ROWS[scene]
    width, height = spec["size"]
    fields = [checkpoint["parameter_" + key] for key in FIELDS]
    with np.load(path, allow_pickle=False) as capture:
        fixed = tuple(capture[name] for name in PROJECTED)
        pose, intrinsics = capture["pose"], capture["intrinsics"]
        ids, offsets = capture["ids"], capture["offsets"]
        tiles = witness_tiles(ids, offsets, row)
        preceding = sum(int(np.flatnonzero(ids[offsets[t]:offsets[t+1]] == row)[0]) for t in tiles)
        check(pose.tobytes() == geometry["W2C"][view].tobytes() and
              intrinsics.tobytes() == geometry["intrinsics"][view].tobytes() and
              capture["stable_ids"].tobytes() == checkpoint["ids"].tobytes() and
              int(capture["stable_ids"][row]) == stable and
              ids.size == reported["actual_interactions"] == choice["view_total_planner_interactions"] and
              len(tiles) == choice["clipped_tiles"] and tiles.tolist() == reported["witness_tiles"] and
              preceding == reported["prefix_membership_count"] == choice["preceding_tile_memberships"] and
              reported["target_frame_sha256"] == choice["authenticated_target_frame"]["sha256"] and
              reported["sampler_sha256"] == sampler, "Actual native projection or frozen provenance differs")
        pure = gradient_reference.project([v.astype(np.float64) for v in fields],
                                          pose.astype(np.float64), intrinsics.astype(np.float64))
        outcomes = {}
        for name, case in reported["cases"].items():
            upstream = capture[f"{name}_upstream"]
            if name == "signed":
                check(upstream.tobytes() == signed_cotangent(ids, offsets, row, width, height, SEED).tobytes(),
                      "Signed cotangent seed or actual native tile support differs")
            projected_means = capture[f"{name}_projected_means"]
            projected_conics = capture[f"{name}_projected_conics"]
            original = capture[f"{name}_original_world_means"]
            packed = pack(fixed[0], capture["depths"], capture["covariance"], fields[1], fields[2],
                          projected_means, projected_conics, original, capture["clamped"])
            mask = expected_mask(packed)
            reduced = capture[f"{name}_candidate"]
            direction = capture[f"{name}_directional_world_means"]
            directional_mask = capture[f"{name}_directional_mask"]
            keep = np.arange(4096) != row
            check(mask[row] and reduced[:, 3].tobytes() == directional_mask.tobytes() == mask.astype("f").tobytes() and
                  reduced[~mask, :3].tobytes() == original[~mask].tobytes() and direction[keep].tobytes() ==
                  original[keep].tobytes(), "Mean-branch eligibility or original bypass changed")
            summaries = capture[f"{name}_directional_tile_summaries"]
            lanes = capture[f"{name}_directional_lanes"]
            total = np.zeros(4, dtype=np.float32)
            flags = []
            check(summaries.shape == (len(tiles), 4) and lanes.shape == (len(tiles), 256, 7) and
                  np.isfinite(lanes).all() and np.isfinite(summaries).all(), "Invalid tile partial archive")
            for tile, part, lanes_per_tile in zip(tiles, summaries, lanes, strict=True):
                total += part
                yy, xx = tile_pixels(tile, width, height)
                selected = (yy.ravel() % 16)*16+xx.ravel() % 16
                chosen = lanes_per_tile[selected, 3].astype(bool)
                check(np.all((lanes_per_tile[:, 3] == 0) | (lanes_per_tile[:, 3] == 1)) and
                      int(part[3]) == int(lanes_per_tile[:, 3].sum()) == int(chosen.sum()) and
                      np.all(lanes_per_tile[:, 4][lanes_per_tile[:, 3].astype(bool)] >= np.float32(1/255)),
                      "Native branch flag or alpha condition differs")
                flags.append(chosen)
            check(total.tobytes() == capture[f"{name}_directional"].tobytes() and
                  total[:3].tobytes() == direction[row].tobytes(), "Ordered native tile sum differs")
            native_projection, native_active, native_layers = projected_reference(fixed, ids, offsets, row, upstream)
            pure_projection, pure_active, pure_layers = projected_reference(pure, ids, offsets, row, upstream)
            active = np.concatenate(flags)
            check(np.array_equal(active, native_active) and int(active.sum()) == case["fixed_active_pixels"] ==
                  case["directional"]["native_active_pixels"] and case["directional"]["fixed_reference_branch_difference_count"] == 0 and
                  int(pure_active.sum()) == case["pure_active_pixels"] and np.count_nonzero(native_layers != pure_layers) ==
                  case["branch_difference_count"], "Archived native layer visibility differs")
            anchor = (projected_means[row], projected_conics[row], np.zeros(1), np.zeros(3))
            stage, stage_fd = mean_reference(fields, row, pose, intrinsics, anchor)
            full, full_fd = mean_reference(fields, row, pose, intrinsics, native_projection)
            pure_world, pure_fd = mean_reference(fields, row, pose, intrinsics, pure_projection)
            check(dict(stage=stage_fd, fixed=full_fd, pure=pure_fd) == case["convergence"] and
                  all(v["passed"] for v in (stage_fd, full_fd, pure_fd)), "Reference central difference did not converge")
            evidence = dict(reduced_stage=compare(reduced[row, :3], stage),
                            reduced_fixed=compare(reduced[row, :3], full),
                            reduced_pure=compare(reduced[row, :3], pure_world),
                            directional_fixed=compare(direction[row], full),
                            directional_pure=compare(direction[row], pure_world))
            check(evidence["reduced_stage"] == case["stage_local"] and
                  evidence["reduced_fixed"] == case["fixed_native_forward_product"] and
                  evidence["reduced_pure"] == case["pure_fp64_projection_product"] and
                  evidence["directional_fixed"] == case["directional"]["fixed_native_forward_product"] and
                  evidence["directional_pure"] == case["directional"]["pure_fp64_projection_product"],
                  "Independent native or FP64 vector comparison differs")
            outcomes[name] = dict(**evidence, active_pixels=int(active.sum()), changed_fp64_branches=case["branch_difference_count"],
                                  selected_rows=np.flatnonzero(mask).tolist(), exact_directional_nonwitness_rows=4095,
                                  exact_reduced_unselected_rows=int((~mask).sum()))
    reduced = all(v["reduced_stage"]["passed"] and v["reduced_fixed"]["passed"] for v in outcomes.values())
    directed = all(v["directional_fixed"]["passed"] for v in outcomes.values())
    check(reduced == reported["fixed_native_forward_reduced_gate"] and directed ==
          reported["fixed_native_forward_directional_gate"], "Published native verdict differs")
    return dict(cases=outcomes, reduced_gate=reduced, directional_gate=directed, native_outputs_sha256=digest(path),
                witness_tiles=tiles.tolist(), actual_interactions=int(ids.size), prefix_memberships=preceding,
                native_loss=reported["native_loss"], resources=reported["resources"])


def audit(report_path):
    raw = read(report_path)
    folder = report_path.with_name(report_path.stem + "_artifacts")
    manifest = read(folder / "manifest.json")
    locks = raw["lock_events"]
    check(raw["phase"] == manifest["phase"] == "368" and raw["status"] == "PASS" and
          raw["manifest"] == manifest and raw["executed_verified"] == 2 and raw["reused"] == 0 and
          [event["event"] for event in locks] == ["acquired", "owner_closed"] and locks[0]["pid"] == locks[1]["pid"],
          "Incomplete Phase 368 worker or lease evidence")
    covered_source(manifest, TREE)
    last_time = datetime.fromisoformat(locks[0]["utc"])
    cases, readings = {}, []
    for worker, job, reported in zip(raw["workers"], manifest["jobs"], raw["matrix"]["cases"], strict=True):
        marker, record, name = worker["checkpoint"], worker["result"], worker["name"]
        scene = job["workload"]
        archive = folder / f"phase368_{scene}_native.npz"
        check(marker == read(folder / f"{name}.checkpoint.json") and record == read(folder / f"{name}.json") and
              record["status"] == "PASS" and marker["returncode"] == 0 and
              record["dependency_inventory_sha"] == raw["runtime_dependency_sha256"] and
              record["job"] == marker["job"] == job and marker["manifest"] == manifest and
              marker["report_sha"] == digest(folder / f"{name}.json") and marker["log_sha"] == digest(folder / f"{name}.log") and
              record["result"] == reported and reported["native_outputs_sha256"] ==
              record["output_checksums"]["native_outputs"] == digest(archive) and
              reported["train_target_reads"] == 1 and reported["raw_source_image_reads"] ==
              reported["dev_reads"] == reported["final_reads"] == reported["optimizer_updates"] == 0 and
              reported["corrected_forward_unchanged"], "Native artifact or scope binding differs")
        readings.extend(gate(marker))
        begins = datetime.fromisoformat(marker["gate"]["confirmations"][0]["utc"])
        ends = datetime.fromisoformat(marker["completed_utc"])
        check(last_time < begins < ends, "Workers overlapped the serialized lease")
        last_time = ends
        cases[scene] = reopen_scene(archive, scene, reported)
    check(set(cases) == set(ROWS) and max(readings) == raw["peak_admitted_pct"] and
          last_time <= datetime.fromisoformat(locks[1]["utc"]), "Unexpected admission or witness scope")
    return dict(phase=368, status="VERIFIED", report_sha256=digest(report_path),
                source_commit=SOURCE, source_tree=TREE, verified_source_files=len(manifest["scripts"]),
                gpu_admission_readings=readings, cases=cases,
                reduced_passed_all=all(v["reduced_gate"] for v in cases.values()),
                directional_passed_all=all(v["directional_gate"] for v in cases.values()),
                train_target_reads=2, dev_reads=0, final_reads=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("report", "input-root", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    os.environ["PHASE368_INPUT_ROOT"] = str(args.input_root.resolve(strict=True))
    determination = audit(args.report)
    with args.out.open("x") as stream:
        json.dump(determination, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
