"""Compare complete v4 and compact loss training on the frozen real-scene budgets."""
from hashlib import sha256
from pathlib import Path
from statistics import median
from struct import pack

import phase383_cold_restart as projection
import phase388_cold_restart as recovery
import run_phase376_directional_full_budget as kitchen
import run_phase380_directional_room_restart as room
from phase140_gpu_lease import require_inherited_lease
from qualification_common import HERE, ROOT, digest
from run_phase140_143 import label
from run_phase297_replay import check
from run_phase337_prepared_process_restart import child, prior, read

STAGE = "389"
WORKLOAD = "paired-loss-training"
SCENES = {"kitchen": kitchen, "room": room}
ROUTES = ("v4", "loss-three")
COST_LIMIT = 0.98
PAIR_SPREAD_LIMIT = 1.10
ARM_SPREAD_LIMIT = 1.15
P376_SHA = "858d79e95b138e3b96ef21884778495b6b916237b635fbe41dbc0ed1baefc6cf"
P388_SHA = "291409c8341010712105157e55657f968420d0482534810489be211d8a54662c"
P376_READBACK = "phase291_320/phase376_directional_full_budget_readback.json"
MODULE = (
    "Testing.mlx3d_rasterizer_experiment.cpp_compat_opt_in_development.integration."
    "phase291_320.phase389_observe_loss_training"
)
SOURCES = tuple(dict.fromkeys(("phase389_paired_loss_training.py", "phase291_320/phase389_observe_loss_training.py",
                              "run_phase376_directional_full_budget.py", "run_phase388_loss_restart.py",
                              kitchen.OBSERVER, kitchen.CONTRACT, P376_READBACK, *recovery.SOURCES)))
ENDPOINT = ("checkpoint_sha256", "preview_descriptor_sha256", "preview_frame_sha256", "preview_interactions",
            "events", "view_indices", "population", "last_loss_sha256")


def kitchen_control(spec):
    supervisor, directory = recovery.archived_supervisor("PHASE389_P376_REPORT", P376_SHA, "376", 7)
    check(supervisor["matrix"]["exact_recovery"] and supervisor["matrix"]["actual_wraps"] == [256, 511] and
          all(digest(ROOT / name) == sha for name, sha in kitchen.PINS.items()), "Frozen Kitchen control differs")
    worker, = recovery.authenticated_workers(supervisor, directory, lambda job: job["mode"] == "observed-reference")
    payload = worker["result"]
    job = payload["job"]
    check(job in kitchen.jobs("376"), "Frozen Kitchen worker job differs")
    out, native = prior(directory, job)
    receipt, _, arrays = kitchen.read_training(out, spec, kitchen.checkpoint_identity(kitchen.V4), 0, kitchen.LIMIT,
                                               None, native["wall_seconds"])
    witness_path = directory / f"{worker['name']}.directional-telemetry.json"
    retained = read(HERE / P376_READBACK)
    check(payload["result"] == native == supervisor["matrix"]["reference"] and
          receipt == read(directory / f"{worker['name']}.stdout.json") and
          digest(out / "receipt.json") == native["receipt_sha256"] and
          digest(witness_path) == native["telemetry_sha256"] and read(witness_path) == native["directional_telemetry"] and
          receipt["checkpoint_sha256"] == native["checkpoint_sha256"] == retained["checkpoint_sha256"] and
          receipt["events"] == native["events"] == retained["events"] and
          len(arrays) == 19 and native["directional_telemetry"]["active_updates"] == 19,
          "Frozen Kitchen control checkpoint, telemetry or readback differs")
    reference = {key: receipt[key] for key in ENDPOINT if key != "last_loss_sha256"}
    reference["last_loss_sha256"] = sha256(pack("<f", receipt["last_loss"])).hexdigest()
    reference.update(active_steps=native["directional_telemetry"]["selected_steps"],
                     pullback_steps=None, control_report_sha256=P376_SHA,
                     control_worker_sha256=worker["checkpoint"]["report_sha"])
    return out, reference


def accepted_room(spec):
    supervisor, directory = recovery.archived_supervisor("PHASE389_P388_REPORT", P388_SHA, "388", 3)
    matrix = supervisor["matrix"]
    manifest = supervisor["manifest"]["scripts"]
    check(matrix["exact_restart_gate"] and matrix["endpoint"] == room.LIMIT and matrix["split_step"] == recovery.SPLIT and
          matrix["tensor_count"] == 19 and matrix["exact_retained_v4_step_outputs"] and matrix["directional_coverage"] and
          all(digest(HERE / path) == manifest[path] for path in recovery.SOURCES), "Frozen Room recovery gate differs")
    native = recovery.authenticated_workers(supervisor, directory, lambda job: job["workload"] == recovery.WORKLOAD)
    check([row["result"]["result"] for row in native] == matrix["workers"] and
          [row["result"]["job"]["mode"] for row in native] == [mode for mode, *_ in recovery.COVERAGE] and
          all(row["result"]["job"]["candidate_sha256"] == recovery.CANDIDATE_SHA and
              row["result"]["job"]["phase387_report_sha256"] == recovery.P387_SHA for row in native),
          "Frozen Room recovery worker matrix differs")
    original_path, control, control_worker_sha = recovery.retained_v4(spec)
    for row in (native[0], native[2]):
        job = row["result"]["job"]
        out, result = projection.previous(directory, job)
        header, arrays = room.codec.load(out / "model.splat", room.checkpoint_identity(room.V4))
        comparison = projection.compare_state(original_path / "model.splat", out / "model.splat", header, arrays)
        check(result == row["result"]["result"] and
              result["preview_frame_sha256"] == control["preview_frame_sha256"] and
              (out / "preview.json").read_bytes() == (original_path / "preview.json").read_bytes() and
              comparison["checkpoint"] and comparison["header"] and all(comparison["tensors"].values()),
              "Frozen compact-loss Room endpoint differs from v4")
    return original_path, dict(**{key: control[key] for key in ENDPOINT},
                               active_steps=control["telemetry"]["active_steps"],
                               pullback_steps=control["telemetry"]["pullback_steps"],
                               control_report_sha256=recovery.screening.previous.profile.REPORT_SHA,
                               control_worker_sha256=control_worker_sha)


def bindings():
    recovery.accepted_candidate()
    prepared = {name: module.inputs() for name, module in SCENES.items()}
    controls = {"kitchen": kitchen_control(prepared["kitchen"][2]), "room": accepted_room(prepared["room"][2])}
    return prepared, controls


def jobs():
    prepared, controls = bindings()
    matrix = []
    for pair, order in enumerate((ROUTES, ROUTES[::-1]), start=1):
        for scene, module in SCENES.items():
            _, _, spec = prepared[scene]
            _, control = controls[scene]
            width, height = spec["size"]
            for position, route in enumerate(order):
                matrix.append(dict(stage=STAGE, kind="real", workload=WORKLOAD, mode=f"{scene}-p{pair}-{route}",
                                   density=f"4096x{width}x{height}", block=len(matrix), scene=scene, route=route,
                                   pair=pair, position=position, start=0, end=module.LIMIT, seed=spec["seed"],
                                   gpu_ceiling=room.GPU_CEILING, descriptor_sha256=module.V4, prepared_sha256=module.STORE,
                                   control_report_sha256=control["control_report_sha256"],
                                   control_worker_sha256=control["control_worker_sha256"],
                                   control_checkpoint_sha256=control["checkpoint_sha256"], phase388_report_sha256=P388_SHA,
                                   phase387_candidate_sha256=recovery.CANDIDATE_SHA))
    return matrix


def same_state(reference, current, header, arrays, identity):
    expected_header, expected = room.codec.load(reference / "model.splat", identity)
    check(len(expected) == len(arrays) == 19 and expected.keys() == arrays.keys(), "Expected 19 named checkpoint tensors")
    exact = {name: tensor.shape == expected[name].shape and tensor.dtype == expected[name].dtype and
             tensor.tobytes() == expected[name].tobytes() for name, tensor in arrays.items()}
    return dict(tensors=exact, header=header == expected_header,
                checkpoint=(current / "model.splat").read_bytes() == (reference / "model.splat").read_bytes(),
                preview_descriptor=(current / "preview.json").read_bytes() == (reference / "preview.json").read_bytes())


def state_pass(comparison):
    return (comparison["header"] and comparison["checkpoint"] and comparison["preview_descriptor"] and
            len(comparison["tensors"]) == 19 and all(comparison["tensors"].values()))


def execute(directory, job, fd):
    matrix = jobs()
    check(job in matrix and require_inherited_lease() == fd, "Unexpected paired loss worker")
    scene = job["scene"]
    module = SCENES[scene]
    descriptor, storage, spec = module.inputs()
    reference, control = kitchen_control(spec) if scene == "kitchen" else accepted_room(spec)
    directory = Path(directory)
    name = label(job)
    out = directory / f"{name}.private"
    telemetry_path = directory / f"{name}.telemetry.json"
    argv = [*module.base_args(descriptor, storage), "--out", str(out), "--steps", str(module.LIMIT),
            "--preview-camera", module.CAMERA]
    process = child(directory, name, fd, MODULE, [scene, job["route"], str(telemetry_path), "--", *argv])
    identity = room.checkpoint_identity(module.V4)
    receipt, header, arrays = module.read_training(out, spec, identity, 0, module.LIMIT, None, process["wall_seconds"])
    trace = read(telemetry_path)
    want_resources = [(0, "before"), *((step, "periodic") for step in range(120, module.LIMIT + 1, 120)),
                      (module.LIMIT, "after")]
    check(receipt == read(directory / f"{name}.stdout.json") and trace["pid"] == process["cli_pid"] and
          trace["scene"] == scene and trace["route"] == job["route"] and (trace["start"], trace["end"]) == (0, module.LIMIT) and
          trace["view_indices"] == receipt["view_indices"] and
          trace["cache_limit_bytes"] == trace["ending_cache_limit_bytes"] == 6 * 2**30 and
          trace["persistent_filter_bytes"] == (264 if job["route"] == "loss-three" else 0) and
          [(row["step"], row["point"]) for row in trace["resources"]] == want_resources and
          all(row["allocator"]["active"] + row["allocator"]["cache"] <= 13 * 2**30 and
              (row["point"] == "periodic" or row["free_pct"] >= 20) for row in trace["resources"]) and
          require_inherited_lease() == fd, "Paired native receipt, resources or timing scope differs")
    checks = {"retained_v4": same_state(reference, out, header, arrays, identity)}
    if job["position"]:
        prior_job = matrix[job["block"] - 1]
        check(prior_job["scene"] == scene and prior_job["pair"] == job["pair"] and prior_job["route"] != job["route"],
              "Paired worker predecessor differs")
        preceding, _ = projection.previous(directory, prior_job)
        checks["paired_arm"] = same_state(preceding, out, header, arrays, identity)
    actual = {key: receipt[key] for key in ENDPOINT if key != "last_loss_sha256"}
    actual["last_loss_sha256"] = sha256(pack("<f", receipt["last_loss"])).hexdigest()
    exposure_exact = all(actual[key] == control[key] for key in ("view_indices", "events"))
    outputs_exact = all(actual[key] == control[key] for key in ENDPOINT)
    directional_exact = trace["active_steps"] == control["active_steps"] and (
        control["pullback_steps"] is None or trace["pullback_steps"] == control["pullback_steps"])
    return dict(**process, **actual, scene=scene, mode=job["mode"], route=job["route"], pair=job["pair"],
                position=job["position"], start=0, end=module.LIMIT, block=job["block"],
                checkpoint_fields=19, control_worker_sha256=control["control_worker_sha256"],
                comparison=checks, exact_checkpoint=all(state_pass(row) for row in checks.values()),
                exact_exposures_and_events=exposure_exact, exact_directional_trace=directional_exact,
                exact_endpoint=outputs_exact, training_seconds=receipt["training_seconds"],
                telemetry=trace, telemetry_sha256=digest(telemetry_path), receipt_sha256=digest(out / "receipt.json"))


def summarize(results):
    pids = {row["worker_pid"] for row in results}
    children = {row["cli_pid"] for row in results}
    check(len(results) == len(pids) == len(children) == 8 and not pids & children and
          [row["block"] for row in results] == list(range(8)) and
          all(row["lease_inherited"] and row["returncode"] == 0 for row in results), "Expected eight distinct leased workers")
    summary = {}
    for scene, module in SCENES.items():
        rows = [record for record in results if record["scene"] == scene]
        check(len(rows) == 4 and all(row["end"] == module.LIMIT and row["start"] == 0 and row["checkpoint_fields"] == 19
                                    for row in rows), "Wrong paired scene budget")
        pairs = []
        for number, order in enumerate((ROUTES, ROUTES[::-1]), start=1):
            arms = [row for row in rows if row["pair"] == number]
            check(tuple(row["route"] for row in arms) == order and [row["position"] for row in arms] == [0, 1] and
                  "paired_arm" in arms[1]["comparison"], "Unbalanced paired worker order or missing direct comparison")
            seconds = {row["route"]: row["training_seconds"] for row in arms}
            check(all(0 < row["training_seconds"] <= row["wall_seconds"] for row in arms), "Unbounded CLI training time")
            arm_exact = all(all(row[key] for key in ("exact_checkpoint", "exact_exposures_and_events",
                            "exact_directional_trace", "exact_endpoint")) for row in arms)
            exact = arm_exact and all(arms[0]["telemetry"][key] == arms[1]["telemetry"][key]
                                      for key in ("active_steps", "pullback_steps", "view_indices"))
            pairs.append(dict(pair=number, order=list(order), training_seconds=seconds,
                              paired_ratio=seconds["loss-three"] / seconds["v4"], exact_gate=exact))
        ratios = [pair["paired_ratio"] for pair in pairs]
        spreads = {route: max(pair["training_seconds"][route] for pair in pairs) /
                          min(pair["training_seconds"][route] for pair in pairs) for route in ROUTES}
        ratio_spread = max(ratios) / min(ratios)
        jitter_ok = max(spreads.values()) <= ARM_SPREAD_LIMIT and ratio_spread <= PAIR_SPREAD_LIMIT
        exact = all(pair["exact_gate"] for pair in pairs)
        ratio = median(ratios)
        cost_gate = exact and jitter_ok and ratio <= COST_LIMIT
        disposition = "inexact" if not exact else "incomplete-jitter" if not jitter_ok else "pass" if cost_gate else "cost-fail"
        summary[scene] = dict(steps=module.LIMIT, exact_gate=exact, jitter_gate=jitter_ok, cost_gate=cost_gate,
                              disposition=disposition, median_paired_ratio=ratio, paired_ratio_spread=ratio_spread,
                              arm_spreads=spreads, pairs=pairs)
    return dict(scenes=summary, workers=results, exact_gate=all(row["exact_gate"] for row in summary.values()),
                jitter_gate=all(row["jitter_gate"] for row in summary.values()),
                cost_gate=all(row["cost_gate"] for row in summary.values()), median_ratio_limit=COST_LIMIT,
                paired_ratio_spread_limit=PAIR_SPREAD_LIMIT, arm_spread_limit=ARM_SPREAD_LIMIT,
                performance_scope="Literal CLI training_seconds on the two frozen full trajectories")
