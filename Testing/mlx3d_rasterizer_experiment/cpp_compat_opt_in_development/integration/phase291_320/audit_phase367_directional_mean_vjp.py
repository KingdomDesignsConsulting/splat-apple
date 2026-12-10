"""Independently authenticate the one-tile native directional mean result."""
import argparse
from datetime import datetime
import json
from pathlib import Path

import numpy as np

from phase355_conditioned_inputs import ROW, TILE
from audit_phase362_mean_transport import compared
from qualification_common import HERE, digest, write_report
from run_phase297_replay import check
from run_phase367_directional_mean_vjp import inputs, witnesses


def authenticate(path):
    raw = json.loads(path.read_bytes())
    directory = path.with_name(path.stem + "_artifacts")
    check(raw["phase"] == "367" and raw["status"] == "PASS" and raw["executed_verified"] == 1 and
          raw["reused"] == 0 and raw["peak_admitted_pct"] <= 15, "No complete bounded directional probe")
    lock = raw["lock_events"]
    check([event["event"] for event in lock] == ["acquired", "owner_closed"] and lock[0]["pid"] == lock[1]["pid"],
          "Missing shared GPU lease")
    worker, = raw["workers"]
    checkpoint = worker["checkpoint"]
    gate = checkpoint["gate"]
    first, second = gate["confirmations"]
    check(gate["ceiling"] == 15 and all(event["status"] == "PASS" and 0 <= event["utilization_pct"] <= 15
                                      for event in (first, second)) and
          (datetime.fromisoformat(second["utc"]) - datetime.fromisoformat(first["utc"])).total_seconds() >= 2,
          "Missing spaced GPU admission samples")
    result = worker["result"]["result"]
    stored = directory / (worker["name"] + ".json")
    check(digest(stored) == checkpoint["report_sha"] and json.loads(stored.read_bytes()) == worker["result"] and
          digest(directory / (worker["name"] + ".log")) == checkpoint["log_sha"] and raw["matrix"] == result and
          raw["manifest"] == json.loads((directory / "manifest.json").read_bytes()) and
          all(digest(HERE / file) == sha for file, sha in raw["manifest"]["scripts"].items()),
          "Directional report, log or source archive differs")
    output = directory / "phase367_native_directional_outputs.npz"
    check(digest(output) == result["native_outputs_sha256"] and result["scoped_rows"] == result["scoped_tiles"] == 1 and
          result["raw_image_reads"] == result["optimizer_updates"] == 0 and result["control_bytes_preserved"],
          "Wrong directional probe capture")
    return raw, result, output


def predicted_lanes(capture, frame, lanes):
    """Recompute each directional term from captured Metal factors and d_power."""
    top, left = TILE // 16 * 16, TILE % 16 * 16
    y, x = np.mgrid[top:top+16, left:left+16]
    delta = np.stack((x.ravel(), y.ravel()), axis=1) - capture["means"][ROW].astype(float)
    original = capture["conics"][ROW].astype(float)
    symmetric = (original+original.T)*.5
    basis = frame[1:3].astype(float)
    inv0, ratio, inv1 = map(float, frame[3:6])
    rotation = np.vstack((basis, [-basis[1], basis[0]]))
    whiten = np.array([[inv0,0],[-ratio*inv1,inv1]]) @ rotation
    wdelta = delta @ whiten.T
    axes = frame[12:18].reshape(3,2).astype(float)
    slopes = frame[18:36].reshape(3,3,2).astype(float)
    jacobian = frame[6:12].reshape(2,3).astype(float)
    center = (delta@symmetric)@jacobian
    covariance = np.einsum("pa,ka,pb,jkb->pj", wdelta, axes, wdelta, slopes)
    return lanes[:, 6:7].astype(float)*(center+covariance)


def audit_report(raw, result, output):
    parent, original, reduced = inputs()
    with np.load(parent, allow_pickle=False) as capture, np.load(output, allow_pickle=False) as outputs:
        witnesses(capture)
        frame = outputs["frames"]
        mask = outputs["control_frames"][:, 0]
        check(np.flatnonzero(frame[:, 0]).tolist() == [ROW] and frame[ROW, 0] == 1 and
              mask.tolist() == [0.0, 0.0, 1.0, 0.0], "Native ordinary or clamped eligibility differs")
        cases = {}
        for name in ("loss", "signed"):
            total = outputs[f"{name}_directional"]
            lanes = outputs[f"{name}_lanes"]
            check(lanes.shape == (256, 7) and total.shape == (4,) and np.isfinite(lanes).all() and
                  np.isfinite(total).all() and np.all(lanes[:, 3] == 1) and total[3] == 256,
                  "Native witness activity differs")
            lane_values = lanes[:, :3].astype(float)
            bound = 40*np.finfo(np.float32).eps*np.abs(lane_values).sum(axis=0)
            check(np.all(np.abs(lane_values.sum(axis=0)-total[:3]) <= bound),
                  "Native reduction is inconsistent with retained lane values")
            for route in ("atomic", "deterministic"):
                baseline = capture[f"{route}_{name}_world_means"]
                combined = outputs[f"{route}_{name}_means"]
                keep = np.arange(len(baseline)) != ROW
                check(combined[ROW].tobytes() == total[:3].tobytes() and
                      combined[keep].tobytes() == baseline[keep].tobytes(), "Nonwitness world bytes changed")
            reported = result["cases"][name]
            reference = np.array(original[name]["routes"]["deterministic"]["world_to_native_input_fp64"]["means"]["reference"])
            measured = compared(total[:3].astype(float), reference)
            check(measured == {key: value for key,value in reported["fixed_native_input_fp64"].items() if key != "passed"} and
                  (measured["max_scaled"] <= 1) == reported["fixed_native_input_fp64"]["passed"],
                  "Native product gate differs from the authenticated fixed-input reference")
            precise = np.array(original[name]["routes"]["deterministic"]["world_to_pure_fp64"]["means"]["reference"])
            pure = compared(total[:3].astype(float), precise)
            check(pure == reported["pure_fp64_diagnostic"], "Wrong independently projected FP64 diagnostic")
            independent_lanes = predicted_lanes(capture, frame[ROW], lanes)
            reduced_ratio = {route: reduced[f"{name}_{route}"]["fixed_native_input_product"]["max_scaled"]
                             for route in ("atomic", "deterministic")}
            check(reduced_ratio == reported["reduced_fixed_native_input_ratio"], "Wrong native reduced comparison")
            cases[name] = dict(fixed_native_input_fp64=dict(**measured, passed=measured["max_scaled"] <= 1),
                               pure_fp64_diagnostic=pure, reduced_fixed_native_input_ratio=reduced_ratio,
                               reduced_stage_local_ratio={
                                   route: reduced[f"{name}_{route}"]["stage_local"][str(ROW)]["max_scaled"]
                                   for route in ("atomic", "deterministic")
                               },
                               reduced_pure_fp64_ratio={
                                   route: reduced[f"{name}_{route}"]["pure_fp64_product"]["max_scaled"]
                                   for route in ("atomic", "deterministic")
                               },
                               nonwitness_exact_rows=int(keep.sum()),
                               active_pixels=int(total[3]), minimum_alpha=float(lanes[:, 4].min()),
                               maximum_alpha=float(lanes[:, 4].max()),
                               max_lane_formula_error=float(np.max(np.abs(independent_lanes-lane_values))),
                               max_lane_sum_rounding=float(np.max(np.abs(lane_values.sum(axis=0)-total[:3]))))
        return dict(
            status="VERIFIED", phase=367, native_outputs_sha256=digest(output),
            peak_admitted_pct=raw["peak_admitted_pct"], cases=cases,
            complete_signed_and_loss_gate=all(c["fixed_native_input_fp64"]["passed"] for c in cases.values()),
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--report", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    check(not args.out.exists(), "Directional diagnostic audit output already exists")
    raw, result, output = authenticate(args.report)
    write_report(args.out, dict(report_sha256=digest(args.report), **audit_report(raw,result,output)))
