"""Independently verify retained corrected training arrays and checkpoint pairs."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE.parent))
from audit_phase323_independent_resume import check, digest, read
from audit_phase332_kitchen_archive_replay import gate
from mlx_gs.training import gradient_reference as oracle
from mlx_gs.training import practical_checkpoint as codec
from mlx_gs.training.keyfix_identity import BACKEND
from phase343_keyfix_contract import fixture, oracle_case

CASES = ("ordinary", "even-spill", "odd-wrap")


def identical(a, b):
    return a.shape == b.shape and a.dtype == b.dtype and a.tobytes() == b.tobytes()


def plan(parameters):
    """Reconstruct finite footprints and independently sort both packed-key rules."""
    values = [parameters[k].astype(np.float64) for k in codec.FIELDS]
    centers, conics, _, _ = oracle.project(values, np.eye(4), (16., 16., 0., 0.))
    radii = np.ceil(3 * np.sqrt(np.linalg.eigvalsh(np.linalg.inv(conics))[:, 1]))
    z = parameters["means"][:, 2]
    tiles, points = [], []
    for i, ((x, _), radius) in enumerate(zip(centers, radii, strict=True)):
        if z[i] <= .01:
            continue
        edges = np.clip(np.floor(np.asarray([x-radius, x+radius])/16).astype(int), 0, 1)
        for tile in range(edges[0], edges[1]+1):
            tiles.append(tile)
            points.append(i)
    depth = ((z[points] - z.min()) / (z.max() - z.min() + np.float32(1e-6))
             * np.float32(0xffffffff)).astype(np.uint64)
    tile = np.asarray(tiles, np.uint64)
    source = np.asarray(points, np.int32)
    legacy = source[np.argsort((tile << np.uint64(32)) | depth, kind="stable")]
    corrected = source[np.lexsort((np.arange(len(source)), np.minimum(depth, np.uint64(0xffffffff)), tile))]
    offsets = np.r_[0, np.cumsum(np.bincount(tiles, minlength=2))]
    return legacy, corrected, offsets


def verify_cases(directory, result):
    checks = []
    for name, published in zip(CASES, result["fixtures"], strict=True):
        parameters, expected, offsets = fixture(name)
        legacy, corrected, footprint = plan(parameters)
        actual_reference, gradients, signed = oracle_case(name)
        path = directory / f"{name}.npz"
        check(published["fixture"] == name and published["capture_sha256"] == digest(path), "Native capture identity differs")
        with np.load(path, allow_pickle=False) as record:
            for key, truth in (("v1_ids", legacy), ("v2_ids", corrected), ("v1_offsets", footprint),
                               ("v2_offsets", footprint), ("signed", signed)):
                check(np.array_equal(record[key], truth), f"Native {key} differs: {name}")
            check(np.array_equal(corrected, expected) and np.array_equal(footprint, offsets)
                  and published["reference_ids"] == expected.tolist()
                  and published["reference_offsets"] == offsets.tolist()
                  and published["corrected_ids"] == corrected.tolist()
                  and published["corrected_offsets"] == offsets.tolist()
                  and published["legacy_ids"] == legacy.tolist()
                  and published["legacy_plan_equal"] == bool(np.array_equal(legacy, corrected)),
                  f"Legacy or saturated plan provenance differs: {name}")
            pairs = {"rgb": (actual_reference, 2e-6, 2e-6)}
            pairs.update({field: (gradient, 2e-5, 2e-3)
                          for field, gradient in zip(codec.FIELDS, gradients, strict=True)})
            diffs = {}
            for field, (truth, atol, rtol) in pairs.items():
                original, corrected_value, repeated = (record[f"{mode}_{field}"] for mode in ("v1", "v2", "repeat"))
                check(corrected_value.dtype == np.float32 and original.dtype == np.float32
                      and np.isfinite(original).all() and identical(corrected_value, repeated),
                      f"Native dtype, finiteness or exact repeat differs: {name}/{field}")
                if name == "ordinary":
                    check(identical(original, corrected_value), f"Ordinary parity differs: {field}")
                diffs[field] = oracle.compare(corrected_value, truth, atol, rtol)
                expected_report = published["rgb"] if field == "rgb" else published["signed_vjp"][field]
                check(diffs[field] == expected_report and diffs[field]["passed"],
                      f"Native corrected error differs: {name}/{field}")
            delta = float(np.max(np.abs(record["v1_rgb"] - record["v2_rgb"])))
        check(delta == published["legacy_rgb_delta"] and (delta == 0 if name == "ordinary" else delta > 1e-4)
              and published["passed"] is True, f"Corrected RGB effect differs: {name}")
        checks.append(dict(fixture=name, capture_sha256=digest(path), max_legacy_rgb_difference=delta,
                           corrected_max_rgb_error=diffs["rgb"]["max_abs"],
                           corrected_signed_vjp_max_normalized_error=max(diffs[k]["max_scaled"] for k in codec.FIELDS),
                           all_five_gradients_repeat_exact=True))
    check(result["passed"] is True, "Native corrected numerical gate did not pass")
    return checks


def verify_boundary(directory, result):
    path = directory / "descriptor.json"
    descriptor = read(path)
    descriptor_sha = digest(path)
    identity = f"{BACKEND}:{descriptor_sha}"
    initial, _, _ = fixture("even-spill")
    params_sha = {key: sha256(value.tobytes()).hexdigest() for key, value in initial.items()}
    target_shas = [sha256(np.random.default_rng(seed).uniform(.02,.25,(16,32,3))
                          .astype(np.float32).tobytes()).hexdigest() for seed in (34301, 34302)]
    check(descriptor_sha == result["descriptor_sha256"] and identity == result["identity"] and
          descriptor["version"] == 2 and descriptor["backend"] == result["backend"] == BACKEND
          and descriptor["fixture"] == "phase343-even-spill-v1" and descriptor["seed"] == 34301
          and descriptor["sampler"] == [1, 0] and descriptor["targets"] == target_shas
          and descriptor["parameters"] == params_sha
          and descriptor["camera"] == dict(w=32,h=16,fx=16,fy=16,cx=0,cy=0,w2c="identity"),
          "Synthetic training descriptor provenance differs")

    def load(name, step):
        checkpoint = directory / (name + ".private.splat")
        meta, arrays = codec.load(checkpoint, identity)
        runtime = meta["runtime"]
        check(meta["steps"] == step and meta["identity"] == identity and len(arrays) == 19
              and runtime["sampler_order"] == descriptor["sampler"]
              and runtime["seed"] == descriptor["seed"] and runtime["policy"] == descriptor["policy"],
              "Authenticated checkpoint runtime differs")
        return checkpoint, meta, arrays

    pre_path, pre, pre_arrays = load("step119", 119)
    check(digest(pre_path) == result["step119_sha256"] and pre["population"] == 2
          and pre["runtime"]["edits"] == 0 and result["legacy_identity_rejected"] is True,
          "Pre-edit checkpoint differs")
    try:
        codec.load(pre_path, descriptor_sha)
    except ValueError:
        pass
    else:
        raise ValueError("Bare legacy identity decoded a corrected checkpoint")
    for original, captured in ((initial, result["original"]),
                               ({key: pre_arrays["parameter_" + key] for key in codec.FIELDS}, result["before_edit"])):
        legacy, corrected, offsets = plan(original)
        check(not np.array_equal(legacy, corrected) and captured["changed"] and captured["same_offsets"]
              and captured["interactions"] == int(offsets[-1])
              and captured["min_depth"] == float(original["means"][:, 2].min())
              and captured["max_depth"] == float(original["means"][:, 2].max()),
              "Independent pre-edit replay membership differs")
    verified = []
    for step, row in zip((120, 121), result["rows"], strict=True):
        a_path, a, a_arrays = load(f"live-{step}", step)
        b_path, b, b_arrays = load(f"restored-{step}", step)
        check(a == b and a_path.read_bytes() == b_path.read_bytes()
              and all(identical(a_arrays[k], b_arrays[k]) for k in a_arrays)
              and row["checkpoint_sha256"] == [digest(a_path), digest(b_path)]
              and row["step"] == step and row["view"] == descriptor["sampler"][(step-1)%2]
              and all(row[k] is True for k in ("views_match", "rgb_exact", "loss_exact",
                                                "gradients_exact", "checkpoint_exact"))
              and row["event_live"] == row["event_restored"], "Exact checkpoint, replay, or edit evidence differs")
        verified.append(dict(step=step, checkpoint_sha256=digest(a_path), tensors=19, population=a["population"]))
    edit = result["rows"][0]["event_live"]
    clone, split, prune = (edit[key] for key in ("cloned", "split", "pruned"))
    check(edit["step"] == 120 and clone + split + prune > 0 and edit["before"] == pre["population"]
          and edit["after"] == edit["before"] + clone + split - prune == verified[0]["population"]
          and edit["next_id"] == pre["runtime"]["next_id"] + clone + 2 * split
          and result["scheduled_nonempty"] and result["passed"], "Actual population transaction differs")
    return dict(descriptor_sha256=descriptor_sha, step119_sha256=digest(pre_path), before_edit_changed_interactions=result["before_edit"]["interactions"],
                exact_steps=verified, edit=edit, crossed_legacy_identity_rejected=True)


def audit(report):
    raw = read(report)
    directory = report.with_name(report.stem + "_artifacts").resolve(strict=True)
    manifest, lease = raw["manifest"], raw["lock_events"]
    check(raw["status"] == "PASS" and raw["phase"] == manifest["phase"] == "343"
          and raw["reused"] == 0 and raw["executed_verified"] == len(raw["workers"]) == 1
          and manifest == read(directory / "manifest.json")
          and all(digest(HERE.parent / name) == value for name, value in manifest["scripts"].items())
          and read(directory / "wheel_cache_manifest.json") == read(HERE / "wheels.json")
          and [row["event"] for row in lease] == ["acquired", "owner_closed"] and lease[0]["pid"] == lease[1]["pid"],
          "Physical worker source, dependency or lease evidence differs")
    entry, = raw["workers"]
    job, = manifest["jobs"]
    name = "contracts_depth-key-training_2x32x16_0_world-vjp-and-edit"
    path = directory / (name + ".json")
    worker, marker = read(path), read(path.with_suffix(".checkpoint.json"))
    check(entry == dict(name=name, result=worker, checkpoint=marker)
          and job == worker["job"] == marker["job"] and job["gpu_ceiling"] == 15
          and marker["manifest"] == manifest and marker["returncode"] == 0 and worker["status"] == "PASS"
          and marker["log_sha"] == digest(path.with_suffix(".log")) and marker["report_sha"] == digest(path)
          and worker["dependency_inventory_sha"] == raw["runtime_dependency_sha256"],
          "Physical corrected worker provenance differs")
    actual = worker["result"]
    numerical = verify_cases(path.with_suffix(".vjp"), actual["numerical"])
    boundary = verify_boundary(path.with_suffix(".private"), actual["boundary"])
    check(raw["matrix"]["numerically_qualified"] is actual["passed"] is True and actual["dataset_reads"] == 0
          and worker["output_checksums"] == dict(step119=boundary["step119_sha256"],
                                                 live121=boundary["exact_steps"][-1]["checkpoint_sha256"],
                                                 restored121=boundary["exact_steps"][-1]["checkpoint_sha256"]),
          "Numerical verdict or output bindings differ")
    return dict(phase=343, status="VERIFIED", report_sha256=digest(report), admitted_gpu_pct=gate(marker),
                synthetic_world_vjp=numerical, exact_continuation=boundary, dataset_reads=0)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--report", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    result = audit(args.report)
    with args.out.open("x") as stream:
        json.dump(result, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
