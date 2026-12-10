"""Read native projected/world VJPs with an independent tile-local FP64 oracle."""
import argparse
from datetime import datetime
import json
from pathlib import Path

import numpy as np

from phase355_conditioned_inputs import FIELDS, ROW, ID, PARENT, TILE, VIEW, cpu_projection, fixture
from mlx_gs.training import gradient_reference
from qualification_common import HERE, digest, write_report
from run_phase297_replay import check


PROJECTED = ("means", "conics", "opacities", "colors")
EXPECTED_CHECKPOINT = "950f8dfdf6cfa0e84137aacbd968a3a045b1d9be9004f4a62c2fa05aa24146cb"


def tile_derivative(projected, membership, index, cotangent):
    """Differentiate one fixed-color-compositing row with scalar FP64 branch rules."""
    centers, conics, opacities, colors = [np.asarray(values[membership], dtype=np.float64) for values in projected]
    top, left = (TILE // 16)*16, (TILE % 16)*16
    yy, xx = np.mgrid[top:top+16, left:left+16]
    pixels = np.stack((xx.ravel(), yy.ravel()), axis=1)
    signed = cotangent[top:top+16, left:left+16].reshape(-1, 3).astype(float)
    delta = pixels[None, :, :] - centers[:, None, :]
    power = -.5*np.einsum("rpi,rij,rpj->rp", delta, conics, delta, optimize=True)
    alpha = np.where(power > 0, 0, -np.expm1(-np.exp(np.minimum(power, 0))*opacities))
    alpha = np.where(alpha >= 1/255, alpha, 0)
    products = np.cumprod(1-alpha, axis=0)
    active = (alpha > 0) & (products >= 1e-4)
    effective_alpha = np.where(active, alpha, 0)
    prefix = np.vstack((np.ones((1, len(pixels))), products[:-1]))[index]
    suffix = np.zeros_like(signed)
    for k in range(len(membership)-1, index, -1):
        suffix = effective_alpha[k, :, None]*colors[k] + (1-effective_alpha[k, :, None])*suffix
    witness = active[index]
    alpha_gradient = prefix * np.einsum("pi,pi->p", signed, colors[index] - suffix)
    opacity_gradient = np.where(witness, alpha_gradient * (1-alpha[index]) * np.exp(np.minimum(power[index], 0)), 0)
    power_gradient = opacity_gradient * opacities[index, 0]
    sym_conic = (conics[index]+conics[index].T)*.5
    image_means = np.einsum("p,ij,pj->i", power_gradient, sym_conic, delta[index])
    image_conics = -.5*np.einsum("p,pi,pj->ij", power_gradient, delta[index], delta[index])
    image_color = np.einsum("p,pi->i", prefix*effective_alpha[index], signed)
    return (image_means, image_conics, np.array([opacity_gradient.sum()]), image_color), active


def push_to_world(values, pose, intrinsics, projected):
    """Project and differentiate only the witness row, with the compositor branch held."""
    params = [np.array(value[ROW:ROW+1], dtype=np.float64, copy=True) for value in values]

    def objective(candidate):
        result = gradient_reference.project(candidate, pose, intrinsics)
        return sum(float(np.sum(lhs[0]*rhs)) for lhs, rhs in zip(result, projected, strict=True))

    large = gradient_reference.difference(objective, params, step=1e-6)
    small = gradient_reference.difference(objective, params, step=5e-7)
    convergence = {name: gradient_reference.compare(a, b, 2e-7, 2e-4)
                   for name, a, b in zip(FIELDS, large, small, strict=True)}
    return tuple(grad[0] for grad in small), convergence


def comparison(actual, expected):
    actual, expected = np.asarray(actual, dtype=float), np.asarray(expected, dtype=float)
    outcome = gradient_reference.compare(actual, expected, 8e-6, 3e-4)
    return dict(**outcome, reference=expected.reshape(-1).tolist(), native=actual.reshape(-1).tolist())


def authenticate(path):
    report = json.loads(path.read_bytes())
    directory = path.with_name(path.stem + "_artifacts")
    check(report["phase"] == "355" and report["status"] == "PASS" and
          report["executed_verified"] == 1 and report["reused"] == 0 and report["peak_admitted_pct"] <= 15,
          "Incomplete or unbounded native diagnostic")
    lock = report["lock_events"]
    check([event["event"] for event in lock] == ["acquired", "owner_closed"] and lock[0]["pid"] == lock[1]["pid"],
          "Shared GPU lease was not retained")
    worker, = report["workers"]
    checkpoint = worker["checkpoint"]
    gate = checkpoint["gate"]
    first, second = gate["confirmations"]
    check(gate["ceiling"] == 15 and
          all(event["status"] == "PASS" and 0 <= event["utilization_pct"] <= 15 for event in (first, second)) and
          (datetime.fromisoformat(second["utc"]) - datetime.fromisoformat(first["utc"])).total_seconds() >= 2,
          "Missing spaced shared-GPU admissions")
    result = worker["result"]["result"]
    check(digest(directory / (worker["name"] + ".log")) == checkpoint["log_sha"] and
          digest(directory / (worker["name"] + ".json")) == checkpoint["report_sha"] and
          json.loads((directory / (worker["name"] + ".json")).read_bytes()) == worker["result"] and
          report["matrix"] == result and
          report["manifest"] == json.loads((directory / "manifest.json").read_bytes()) and
          all(digest(HERE / file) == sha for file, sha in report["manifest"]["scripts"].items()),
          "Native worker archive or source bindings differ")
    capture = directory / "phase355_native_capture.npz"
    check(digest(capture) == result["capture_sha256"] and worker["result"]["job"]["checkpoint_sha256"] ==
          EXPECTED_CHECKPOINT and worker["result"]["job"]["view_index"] == VIEW and
          worker["result"]["job"]["stable_id"] == ID and result["train_reads"] == 1 and
          result["dev_reads"] == result["final_reads"] == 0, "Wrong authenticated native witness")
    return report, result, capture


def analyze(capture, outcome):
    spec, _, arrays, _, pose, intrinsics = fixture()
    values = [arrays["parameter_"+name] for name in FIELDS]
    check(spec["checkpoint_sha256"] == EXPECTED_CHECKPOINT and
          all(capture["parameter_"+name].tobytes() == value.tobytes() for name, value in zip(FIELDS, values, strict=True)) and
          np.array_equal(capture["stable_ids"], arrays["ids"]) and np.array_equal(capture["parents"], arrays["parents"]) and
          int(capture["stable_ids"][ROW]) == ID and int(capture["parents"][ROW]) == PARENT and
          np.array_equal(capture["pose"], pose) and np.array_equal(capture["intrinsics"], intrinsics),
          "Native model parameters, camera or lineage differ from the original fixture")
    check(capture["atomic_image"].tobytes() == capture["deterministic_image"].tobytes() and
          capture["atomic_loss"].tobytes() == capture["deterministic_loss"].tobytes(),
          "Native forward parity differs")
    offsets = capture["offsets"]
    ids = capture["ids"]
    check(offsets.size == 193 and ids.size == outcome["actual_interactions"] and
          0 < ids.size <= 2_000_000 and np.all((0 <= ids) & (ids < len(values[0]))) and
          np.all(offsets[1:] >= offsets[:-1]) and offsets[0] == 0 and offsets[-1] == ids.size and
          np.searchsorted(offsets[1:], np.flatnonzero(ids == ROW), side="right").tolist() == [TILE],
          "Invalid authenticated fixed tile plan")
    membership = ids[offsets[TILE]:offsets[TILE+1]]
    index = int(np.flatnonzero(membership == ROW)[0])
    native_projection = [capture[name] for name in PROJECTED]
    pure_projection = gradient_reference.project([value.astype(float) for value in values], pose.astype(float), intrinsics)
    projected_geometry = cpu_projection(dict(zip(FIELDS, values, strict=True)), pose, intrinsics)
    fp32_cov = capture["covariance"][ROW].astype(float)
    cases = {}
    for kind in ("loss", "signed"):
        signed = capture[kind+"_cotangent"]
        check(signed.shape == (192, 256, 3) and (signed > 0).any() and (signed < 0).any(),
              "Expected valid signed image cotangent")
        native, native_active = tile_derivative(native_projection, membership, index, signed)
        pure, pure_active = tile_derivative(pure_projection, membership, index, signed)
        world_native, convergence_native = push_to_world(values, pose, intrinsics, native)
        world_pure, convergence_pure = push_to_world(values, pose, intrinsics, pure)
        record = dict(branch_difference_count=int(np.count_nonzero(native_active != pure_active)),
                      witness_active_pixels_native_input=int(native_active[index].sum()),
                      witness_active_pixels_fp64=int(pure_active[index].sum()),
                      witness_branch_differences=int(np.count_nonzero(native_active[index] != pure_active[index])),
                      native_input_fd_convergence=convergence_native, fp64_fd_convergence=convergence_pure, routes={})
        for route in ("atomic", "deterministic"):
            projected = [capture[f"{route}_{kind}_projected_{name}"][ROW] for name in PROJECTED]
            world = [capture[f"{route}_{kind}_world_{name}"][ROW] for name in FIELDS]
            record["routes"][route] = dict(
                projected_to_native_input_fp64={
                    name: comparison(a, b) for name, a, b in zip(PROJECTED, projected, native, strict=True)},
                projected_to_pure_fp64={
                    name: comparison(a, b) for name, a, b in zip(PROJECTED, projected, pure, strict=True)},
                world_to_native_input_fp64={
                    name: comparison(a, b) for name, a, b in zip(FIELDS, world, world_native, strict=True)},
                world_to_pure_fp64={
                    name: comparison(a, b) for name, a, b in zip(FIELDS, world, world_pure, strict=True)},
            )
        record["deterministic_direct_shape"] = {}
        for name in ("scales", "quaternions"):
            direct = capture[f"deterministic_{kind}_direct_{name}"][ROW]
            world = capture[f"deterministic_{kind}_world_{name}"][ROW]
            record["deterministic_direct_shape"][name] = dict(
                identical_bytes=direct.tobytes() == world.tobytes(),
                max_absolute_difference=float(np.max(np.abs(direct.astype(float) - world.astype(float)))),
            )
        cases[kind] = record
    return dict(witness_index=ROW, stable_id=ID, parent_id=PARENT, view_index=VIEW, tile=TILE, fp64_geometry=projected_geometry,
                fp32_covariance=fp32_cov.tolist(), fp32_covariance_condition=float(np.linalg.cond(fp32_cov)),
                fp32_determinant=float(capture["determinant"][ROW]), det_floor=bool(capture["clamped"][ROW]),
                native_loss_world_parity=outcome["world_loss_comparison"], cases=cases)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--report", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    check(not args.out.exists(), "Diagnostic audit output already exists")
    report, result, capture = authenticate(args.report)
    with np.load(capture, allow_pickle=False) as native:
        data = analyze(native, result)
    write_report(args.out, dict(status="VERIFIED", phase=355, report_sha256=digest(args.report),
                                native_capture_sha256=digest(capture), peak_admitted_pct=report["peak_admitted_pct"], **data))
