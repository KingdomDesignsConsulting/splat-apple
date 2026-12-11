"""Verify sustained Kitchen tiles and a genuinely cold resumed endpoint."""

from hashlib import sha256
from pathlib import Path
from statistics import median
from struct import pack

import phase388_cold_restart as recovery
import phase389_paired_loss_training as prior_loss
import run_phase376_directional_full_budget as kitchen
from phase140_gpu_lease import require_inherited_lease
from phase291_320 import phase401_raster_subgroup_liveness as candidate
from qualification_common import HERE, digest
from run_phase140_143 import label
from run_phase297_replay import check
from run_phase337_prepared_process_restart import child, prior, read

STAGE = "403"
WORKLOAD = "kitchen-sustained-tile-liveness"
ROUTES = ("compact", "tiles")
COLD_START = 119
SIGNED_STEPS = (118, 119, 120, 121, 239, 240, 255, 256, 257, 359, 360, 479, 480, 510, 511, 512, 599, 600)
CANDIDATE_FILE = "phase401_raster_subgroup_liveness.py"
CANDIDATE_SHA = "c44e79d00cabf831e59cc19076a60d24de0a192d7ea131be4a4deb22fd3ff615"
TILE_SHA = "fa1b608ae8f8564058569035fc9491190f05e0f970165f0f4ffa7eace20991ca"
BASE_TILE_SHA = "ffc7c5e0b88dbdc4951ada11d344a76ac51161aa005eebbb8c6728b3f79ef623"
P401_SHA = "8acf1ed239cb376ca07d32ae3e9dcd8a5cc3d9afc9b5fb5797742ae717b8412f"
P376_PREFIX_SHA = "c096045ebdaa07ff99ba2322a9bf94ff148b1de8ce0fa4618a8311a5b118c6bc"
MODULE = (
    "Testing.mlx3d_rasterizer_experiment.cpp_compat_opt_in_development.integration."
    "phase291_320.phase403_observe_kitchen_tiles"
)
SOURCES = tuple(dict.fromkeys((
    "phase403_kitchen_sustained_tiles.py", "phase291_320/phase403_observe_kitchen_tiles.py",
    *candidate.SOURCES, *prior_loss.SOURCES, "run_phase401_kitchen_subgroup_liveness.py",
    "run_phase332_kitchen_archive_replay.py",
)))
ENDPOINT = prior_loss.ENDPOINT
COMPARE_TRACES = ("view_indices", "backward_steps", "active_steps", "pullback_steps", "signed_steps")


def binding():
    recovery.accepted_candidate()
    p401, artifacts = recovery.archived_supervisor("PHASE403_P401_REPORT", P401_SHA, "401", 1)
    witness, = recovery.authenticated_workers(p401, artifacts, lambda job: job["workload"] == "kitchen-tile-liveness")
    pinned = f"phase291_320/{CANDIDATE_FILE}"
    source_proof = candidate.cpu_preflight()
    check(all(digest(HERE / name) == sha for name, sha in p401["manifest"]["scripts"].items()) and
          digest(HERE / pinned) == p401["manifest"]["scripts"][pinned] == CANDIDATE_SHA and
          witness["result"]["job"]["tile_source_sha256"] == source_proof["candidate_tile_sha256"] == TILE_SHA and
          source_proof["original_tile_sha256"] == BASE_TILE_SHA and
          witness["result"]["result"] == p401["matrix"] and
          all(p401["matrix"][gate] for gate in ("exact_gate", "opportunity_gate", "cost_gate")) and
          p401["matrix"]["disposition"] == "PASS", "Past exact Kitchen tile screen or shader identity differs")

    descriptor, storage, spec = kitchen.inputs()
    reference, control = prior_loss.kitchen_control(spec)
    p376, p376_dir = recovery.archived_supervisor("PHASE389_P376_REPORT", prior_loss.P376_SHA, "376", 7)
    prefix_row, preview_row = recovery.authenticated_workers(
        p376, p376_dir, lambda job: job["mode"] in ("to-119", "preview"))
    prefix_job = prefix_row["result"]["job"]
    out, prefix_result = prior(p376_dir, prefix_job)
    prefix = out / "model.splat"
    prefix_receipt, _, tensors = kitchen.read_training(
        out, spec, kitchen.checkpoint_identity(kitchen.V4), 0, COLD_START, None, prefix_result["wall_seconds"])
    check(digest(prefix) == prefix_receipt["checkpoint_sha256"] == P376_PREFIX_SHA and
          len(tensors) == 19 and prefix_job["end"] == COLD_START and
          p376["matrix"]["exact_recovery"] and p376["matrix"]["actual_wraps"] == [256, 511],
          "Authenticated step-119 Kitchen prefix differs")
    preview_result = preview_row["result"]["result"]
    png = p376_dir / f"{preview_row['name']}.private" / "preview.png"
    check(preview_row["result"]["job"]["mode"] == "preview" and
          preview_result["checkpoint_sha256"] == control["checkpoint_sha256"] and
          preview_result["preview_frame_sha256"] == control["preview_frame_sha256"] and
          digest(png) == preview_result["png_sha256"], "Authentic Phase 376 cold preview differs")
    return descriptor, storage, spec, reference, control, prefix, preview_result, witness["checkpoint"]["report_sha"]


def jobs(stage):
    _, _, spec, _, control, _, _, witness = binding()
    check(stage == STAGE and kitchen.GPU_CEILING == 15, "Unexpected sustained Kitchen GPU matrix")
    common = dict(stage=STAGE, kind="real", workload=WORKLOAD, scene="kitchen", density="4096x640x480",
                  seed=spec["seed"], gpu_ceiling=kitchen.GPU_CEILING, descriptor_sha256=kitchen.V4,
                  prepared_sha256=kitchen.STORE, phase401_report_sha256=P401_SHA, phase401_worker_sha256=witness,
                  shader_sha256=TILE_SHA, phase376_report_sha256=prior_loss.P376_SHA,
                  endpoint_sha256=control["checkpoint_sha256"], prefix_sha256=P376_PREFIX_SHA)
    matrix = []
    for pair, order in enumerate((ROUTES, ROUTES[::-1]), start=1):
        for route in order:
            matrix.append(dict(common, mode=f"p{pair}-{route}", block=len(matrix), route=route, pair=pair,
                               start=0, end=kitchen.LIMIT))
    return matrix + [dict(common, mode="cold-119-to-600", block=4, route="tiles", pair=0,
                          start=COLD_START, end=kitchen.LIMIT),
                     dict(common, mode="cold-preview", block=5, route="preview", pair=0,
                          start=kitchen.LIMIT, end=kitchen.LIMIT)]


def preview_worker(directory, name, out, fd, matrix, spec, expected):
    from PIL import Image

    resumed, prior_result = prior(directory, matrix[4])
    telemetry = directory / f"{name}.telemetry.json"
    process = child(directory, name, fd, MODULE, ["preview", str(telemetry), "--",
        "--descriptor", str(resumed / "preview.json"), "--descriptor-sha256", prior_result["preview_descriptor_sha256"],
        "--checkpoint", str(resumed / "model.splat"), "--out", str(out),
    ])
    receipt = read(out / "receipt.json")
    trace = read(telemetry)
    png = out / "preview.png"
    with Image.open(png, formats=("PNG",)) as image:
        check(image.mode == "RGB" and list(image.size) == spec["size"], "Unexpected resumed Kitchen PNG raster")
        decoded = sha256(image.tobytes()).hexdigest()
    check(receipt == read(directory / f"{name}.stdout.json") and receipt["status"] == "PASS" and
          receipt["checkpoint_sha256"] == digest(resumed / "model.splat") and
          receipt["descriptor_sha256"] == digest(resumed / "preview.json") and
          receipt["png_sha256"] == digest(png) and receipt["step"] == kitchen.LIMIT and
          receipt["identity"] == kitchen.checkpoint_identity(kitchen.V4) and
          receipt["size"] == spec["size"] and receipt["role"] == "train" and
          receipt["camera_id"] == kitchen.CAMERA and receipt["render"]["interactions"] == prior_result["preview_interactions"] and
          receipt["renderer"] == kitchen.preview.KEYFIX_RENDERER and
          trace["pid"] == process["cli_pid"] and trace["mode"] == "cold-preview" and
          trace["cache_limit_bytes"] == trace["ending_cache_limit_bytes"] == 6 * 2**30 and
          len(trace["resources"]) == 2 and all(
              row["free_pct"] >= 20 and row["thermal"] and
              row["allocator"]["active"] + row["allocator"]["cache"] <= 13 * 2**30 for row in trace["resources"]) and
          require_inherited_lease() == fd,
          "Resumed Kitchen preview did not use the authenticated public preview path")
    observed = dict(checkpoint_sha256=receipt["checkpoint_sha256"], preview_frame_sha256=receipt["frame_sha256"],
                    png_sha256=receipt["png_sha256"], decoded_rgb_sha256=decoded)
    return dict(**process, **observed, exact_preview=all(observed[key] == expected[key] for key in observed),
                receipt_sha256=digest(out / "receipt.json"), telemetry_sha256=digest(telemetry), trace=trace)


def execute(directory, job, fd):
    matrix = jobs(STAGE)
    check(job in matrix and require_inherited_lease() == fd, "Unexpected Kitchen sustained tile worker")
    descriptor, storage, spec, reference, control, prefix, preview, _ = binding()
    directory = Path(directory)
    name = label(job)
    out = directory / f"{name}.private"
    if job["mode"] == "cold-preview":
        return dict(preview_worker(directory, name, out, fd, matrix, spec, preview), mode=job["mode"],
                    block=job["block"], route="preview")

    start, end, route = (job[key] for key in ("start", "end", "route"))
    telemetry = directory / f"{name}.telemetry.json"
    argv = [*kitchen.base_args(descriptor, storage), "--out", str(out), "--steps", str(end-start),
            "--preview-camera", kitchen.CAMERA]
    resume_sha = P376_PREFIX_SHA if start else None
    if start:
        argv += ["--resume", str(prefix), "--resume-sha256", resume_sha]
    process = child(directory, name, fd, MODULE, [route, str(start), str(telemetry), "--", *argv])
    identity = kitchen.checkpoint_identity(kitchen.V4)
    receipt, header, arrays = kitchen.read_training(out, spec, identity, start, end, resume_sha, process["wall_seconds"])
    trace = read(telemetry)
    expected_resources = [(start, "before"), *((i, "periodic") for i in kitchen.EDITS if i > start), (end, "after")]
    check(receipt == read(directory / f"{name}.stdout.json") and trace["pid"] == process["cli_pid"] and
          (trace["start"], trace["end"], trace["route"], trace["resume_sha256"]) == (start, end, route, resume_sha) and
          trace["tile_source_sha256"] == TILE_SHA and trace["setup_ns"] > 0 and
          trace["route_tile_source_sha256"] == (TILE_SHA if route == "tiles" else BASE_TILE_SHA) and
          0 <= trace["prefix_capture_excluded_seconds"] <= process["wall_seconds"] - receipt["training_seconds"] and
          trace["cache_limit_bytes"] == trace["ending_cache_limit_bytes"] == 6 * 2**30 and
          [(r["step"], r["point"]) for r in trace["resources"]] == expected_resources and
          all(r["allocator"]["active"] + r["allocator"]["cache"] <= 13 * 2**30 and
              (r["point"] == "periodic" or r["free_pct"] >= 20) for r in trace["resources"]) and
          [r["step"] for r in trace["backward_steps"]] == list(range(start+1, end+1)) and
          [r["step"] for r in trace["signed_steps"]] == [i for i in SIGNED_STEPS if start < i <= end] and
          require_inherited_lease() == fd, "Sustained Kitchen CLI outputs, trace or admitted resources differ")
    prefix_artifact = telemetry.with_name(telemetry.stem + "-step119.splat")
    captured = trace["prefix_checkpoint_sha256"]
    if start:
        prefix_exact = (digest(prefix) == P376_PREFIX_SHA and captured is None and not prefix_artifact.exists() and
                        trace["prefix_capture_excluded_seconds"] == 0)
    else:
        ph, values = kitchen.codec.load(prefix_artifact, identity)
        prefix_exact = (captured == digest(prefix_artifact) == P376_PREFIX_SHA and ph["steps"] == COLD_START and
                        len(values) == 19 and prefix_artifact.read_bytes() == prefix.read_bytes() and
                        trace["prefix_capture_excluded_seconds"] > 0)
    state = prior_loss.same_state(reference, out, header, arrays, identity)
    endpoint = {key: receipt[key] for key in ENDPOINT if key != "last_loss_sha256"}
    endpoint["last_loss_sha256"] = sha256(pack("<f", receipt["last_loss"])).hexdigest()
    exact_endpoint = all(endpoint[key] == control[key] for key in ENDPOINT if key not in ("events", "view_indices"))
    exact_exposure = (endpoint["view_indices"] == trace["view_indices"] == control["view_indices"][start:] and
                      endpoint["events"] == [edit for edit in control["events"] if edit["step"] > start])
    direction = trace["active_steps"] == [entry for entry in control["active_steps"] if entry["step"] > start]
    return dict(**process, **endpoint, mode=job["mode"], block=job["block"], route=route, pair=job["pair"], start=start,
                end=end, checkpoint_fields=len(arrays), comparison=state, exact_prefix=prefix_exact,
                exact_checkpoint=prior_loss.state_pass(state), exact_endpoint=exact_endpoint,
                exact_exposure=exact_exposure, exact_directional=direction, training_seconds=receipt["training_seconds"],
                trace=trace, telemetry_sha256=digest(telemetry), receipt_sha256=digest(out / "receipt.json"))


def summarize(results):
    check(len(results) == 6 and [row["block"] for row in results] == list(range(6)) and
          len({row["worker_pid"] for row in results} | {row["cli_pid"] for row in results}) == 12 and
          all(row["lease_inherited"] and row["returncode"] == 0 for row in results), "Expected six distinct leased jobs")
    full, cold, preview = results[:4], results[4], results[5]
    gates = ("exact_prefix", "exact_checkpoint", "exact_endpoint", "exact_exposure", "exact_directional")
    exact_training = all(all(row[key] for key in gates) and row["checkpoint_fields"] == 19 for row in full + [cold])
    reference = full[0]["trace"]
    full_traces = all(all(row["trace"][key] == reference[key] for key in COMPARE_TRACES) for row in full)
    cold_traces = (cold["trace"]["view_indices"] == reference["view_indices"][COLD_START:] and all(
        cold["trace"][key] == [entry for entry in reference[key]
                               if (entry if key == "pullback_steps" else entry["step"]) > COLD_START]
        for key in COMPARE_TRACES if key != "view_indices"))
    check((cold["start"], cold["end"], cold["route"], preview["route"]) ==
          (COLD_START, kitchen.LIMIT, "tiles", "preview"), "Sustained Kitchen cold verification matrix differs")
    pairs = []
    for i, order in enumerate((ROUTES, ROUTES[::-1]), start=1):
        arms = full[(i-1)*2:i*2]
        check(tuple(row["route"] for row in arms) == order and all(
            row["pair"] == i and row["start"] == 0 and row["end"] == kitchen.LIMIT and
            0 < row["training_seconds"] <= row["wall_seconds"] for row in arms), "Paired Kitchen timing order or clock differs")
        times = {row["route"]: row["training_seconds"] for row in arms}
        pairs.append(dict(pair=i, order=list(order), training_seconds=times, paired_ratio=times["tiles"]/times["compact"]))
    ratios = [row["paired_ratio"] for row in pairs]
    spreads = {route: max(row["training_seconds"][route] for row in pairs) /
                      min(row["training_seconds"][route] for row in pairs) for route in ROUTES}
    ratio_spread = max(ratios)/min(ratios)
    jitter = max(spreads.values()) <= prior_loss.ARM_SPREAD_LIMIT and ratio_spread <= prior_loss.PAIR_SPREAD_LIMIT
    exact = exact_training and full_traces and cold_traces and preview["exact_preview"]
    speed = median(ratios)
    return dict(exact_gate=exact, exact_training=exact_training, exact_full_traces=full_traces,
                exact_cold_suffix_traces=cold_traces, exact_cold_public_preview=preview["exact_preview"],
                jitter_gate=jitter, cost_gate=exact and jitter and speed <= prior_loss.COST_LIMIT,
                median_paired_ratio=speed, paired_ratio_spread=ratio_spread, arm_spreads=spreads,
                median_ratio_limit=prior_loss.COST_LIMIT, paired_ratio_spread_limit=prior_loss.PAIR_SPREAD_LIMIT,
                arm_spread_limit=prior_loss.ARM_SPREAD_LIMIT, pairs=pairs, workers=results,
                prepared_training_only=True, raw_reads=0, dev_reads=0, final_reads=0)
