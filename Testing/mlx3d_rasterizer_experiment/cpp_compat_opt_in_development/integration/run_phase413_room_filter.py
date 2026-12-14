"""Qualify the fixed forward filter against continuous and resumed Room controls."""

from hashlib import sha256
import json
import os
from pathlib import Path
from time import sleep
from unittest.mock import patch

import phase140_gpu_lease as lease
import phase388_cold_restart as recovery
import run_phase405_installed_subgroup_tiles as controls
import run_phase412_kitchen_sustained_filter as sustained
from phase147_evidence import indexed
from qualification_common import HERE, command, digest, invariants, inventory, metadata, write_report
from run_phase140_143 import label
from run_phase297_replay import check
from run_phase337_prepared_process_restart import child, read

STAGE = "413"
WORKLOAD = "room-filter"
CONTRACT = "phase291_320/PHASE413_ROOM_FILTER_CONTRACT.md"
MODULE = recovery.MODULE.rsplit(".", 1)[0] + ".phase413_observe_room_filter"
P412_SHA = "cd22b48ac2547eff1526cf7879be332996809cb3f1c4b2037d97885b08a48a7f"
SOURCES = tuple(dict.fromkeys((Path(__file__).name, CONTRACT, "phase291_320/phase413_observe_room_filter.py",
                             "run_phase405_installed_subgroup_tiles.py", *controls.SOURCES, *sustained.SOURCES)))
room = controls.room
guard = sustained.guard
supervisor = sustained.supervisor
TRACE = ("view_indices", "active_steps", "pullback_steps", "step_outputs")
COVERAGE = (("full", 0, 241), ("resume", 117, 241), ("preview", 241, 241))


def references():
    source, installed = controls.references()
    report, directory = recovery.archived_supervisor("PHASE389_P388_REPORT", controls.earlier.training.P388_SHA, "388", 3)
    row, = recovery.authenticated_workers(report, directory, lambda job: job["mode"] == "candidate-full")
    full = row["result"]["result"]
    check(read(installed[0] / "receipt.json")["checkpoint_sha256"] == full["checkpoint_sha256"] and
          digest(installed[0] / "receipt.json") == full["receipt_sha256"] and
          len(full["telemetry"]["active_steps"]) == 52 and
          [event["step"] for event in full["events"]] == [120, 240],
          "Unexpected continuous Room control")
    return source, installed, full


def jobs(stage):
    check(stage == STAGE and len(P412_SHA) == 64 and room.GPU_CEILING == 15, "Missing qualified Kitchen pin")
    report, directory = recovery.archived_supervisor("PHASE413_P412_REPORT", P412_SHA, "412", 6)
    rows = recovery.authenticated_workers(report, directory, lambda job: job["workload"] == sustained.WORKLOAD)
    matrix = sustained.summarize([row["result"]["result"] for row in rows])
    check(matrix == report["matrix"] and all(matrix[key] for key in ("exact_gate", "jitter_gate", "cost_gate")) and
          report["lock_events"][-1]["event"] == "owner_closed" and
          all(digest(HERE / key) == sha for key, sha in report["manifest"]["scripts"].items()),
          "Sustained Kitchen qualification differs")
    source, _, full = references()
    _, _, spec = room.inputs()
    return [dict(stage=stage, kind="real", workload=WORKLOAD, mode=mode, start=start, end=end, block=block,
                 scene="room", density="4096x384x256", seed=spec["seed"], gpu_ceiling=15,
                 descriptor_sha256=room.V4, prepared_sha256=room.STORE, prefix_sha256=digest(source[0] / "model.splat"),
                 endpoint_sha256=full["checkpoint_sha256"], phase412_report_sha256=P412_SHA,
                 phase388_report_sha256=controls.earlier.training.P388_SHA, phase390_report_sha256=controls.P390_SHA,
                 filter_proof=sustained.fixed.cpu_preflight(), shader_sha256=sustained.prior.TILE_SHA)
            for block, (mode, start, end) in enumerate(COVERAGE)]


def preview(directory, job, fd, matrix, installed, source):
    from PIL import Image

    name = label(job)
    out = directory / f"{name}.private"
    model, resumed = recovery.projection.previous(directory, matrix[1])
    path = directory / f"{name}.telemetry.json"
    process = child(directory, name, fd, MODULE, ["preview", str(path), "--", "--descriptor",
        model / "preview.json", "--descriptor-sha256", resumed["preview_descriptor_sha256"],
        "--checkpoint", model / "model.splat", "--out", out])
    trace, receipt = read(path), read(out / "receipt.json")
    png = out / "preview.png"
    with Image.open(png, formats=("PNG",)) as image:
        check(image.mode == "RGB" and image.size == (384, 256), "Unexpected preview dimensions")
        rgb = sha256(image.tobytes()).hexdigest()
    expected = read(source[-2] / "receipt.json")
    check(trace["pid"] == process["cli_pid"] and trace["mode"] == "cold-preview" and
          trace["cache_limit_bytes"] == trace["ending_cache_limit_bytes"] == 6 * 2**30 and
          len(trace["resources"]) == 2 and all(row["free_pct"] >= 20 and row["thermal"] and
              row["allocator"]["active"] + row["allocator"]["cache"] <= 13 * 2**30 for row in trace["resources"]) and
          read(directory / f"{name}.stdout.json") == receipt == dict(expected, render=receipt["render"]) and
          receipt["render"]["device"] == "Apple M4" and receipt["render"]["interactions"] == resumed["preview_interactions"] and
          receipt["frame_sha256"] == resumed["preview_frame_sha256"] == installed[-1]["frame_sha256"] and
          receipt["checkpoint_sha256"] == resumed["checkpoint_sha256"] == job["endpoint_sha256"] and
          receipt["png_sha256"] == digest(png) and rgb == installed[-1]["decoded_rgb_sha256"] and
          png.read_bytes() == installed[2].read_bytes() == (source[-2] / "preview.png").read_bytes(),
          "Room public preview, resources or controls differ")
    return dict(**process, mode=job["mode"], checkpoint_sha256=receipt["checkpoint_sha256"],
                frame_sha256=receipt["frame_sha256"], decoded_rgb_sha256=rgb, png_sha256=digest(png),
                telemetry=trace, telemetry_sha256=digest(path), receipt_sha256=digest(out / "receipt.json"),
                exact_preview=True)


def execute(directory, job, fd, matrix):
    source, installed, full = references()
    if job["mode"] == "preview":
        return preview(directory, job, fd, matrix, installed, source)
    descriptor, storage, spec = room.inputs()
    start, end = job["start"], job["end"]
    name = label(job)
    out = directory / f"{name}.private"
    path = directory / f"{name}.telemetry.json"
    arguments = [*room.base_args(descriptor, storage), "--steps", str(end-start), "--out", out,
                 "--preview-camera", room.CAMERA]
    if start:
        arguments.extend(["--resume", source[0] / "model.splat", "--resume-sha256", job["prefix_sha256"]])
    process = child(directory, name, fd, MODULE, ["fixed", str(start), str(end), str(path), "--", *arguments])
    trace = read(path)
    sustained.verify_dispatch(trace, "fixed", start, end)
    receipt, header, arrays = room.read_training(out, spec, room.checkpoint_identity(room.V4), start, end,
                                                job["prefix_sha256"] if start else None, process["wall_seconds"])
    control = installed[1] if start else installed[0]
    expected = read(control / "receipt.json")
    native = installed[-2] if start else full
    state = recovery.projection.compare_state(control / "model.splat", out / "model.splat", header, arrays)
    check(read(directory / f"{name}.stdout.json") == receipt == dict(expected, training_seconds=receipt["training_seconds"]) and
          trace["pid"] == process["cli_pid"] and (trace["start"], trace["end"]) == (start, end) and
          trace["cache_limit_bytes"] == trace["ending_cache_limit_bytes"] == 6 * 2**30 and
          trace["persistent_filter_bytes"] == 264 and
          [(r["step"], r["point"]) for r in trace["resources"]] ==
          [(start, "before"), *((i, "periodic") for i in range(start+1, end+1) if i % 60 == 0), (end, "after")] and
          all(r["free_pct"] >= 20 and r["thermal"] and r["allocator"]["active"] + r["allocator"]["cache"] <= 13 * 2**30
              for r in trace["resources"]) and
          all(trace[key] == native["telemetry"][key] for key in TRACE) and
          [r["step"] for r in trace["step_outputs"]] == list(recovery.WINDOW) and
          receipt["checkpoint_sha256"] == job["endpoint_sha256"] and
          state["checkpoint"] and state["header"] and len(state["tensors"]) == 19 and all(state["tensors"].values()) and
          (out / "preview.json").read_bytes() == (control / "preview.json").read_bytes() and
          (out / "model.splat").read_bytes() == (source[1] / "model.splat").read_bytes(),
          "Room exact continuation, telemetry or resources differ")
    return dict(**process, mode=job["mode"], start=start, end=end, events=receipt["events"],
                checkpoint_sha256=receipt["checkpoint_sha256"], preview_descriptor_sha256=receipt["preview_descriptor_sha256"],
                preview_frame_sha256=receipt["preview_frame_sha256"], preview_interactions=receipt["preview_interactions"],
                receipt_sha256=digest(out / "receipt.json"), telemetry_sha256=digest(path), telemetry=trace,
                comparison=state, exact_control=True)


def worker(args):
    fd = lease.require_inherited_lease()
    job = json.loads(args.worker)
    try:
        matrix = jobs(STAGE)
        wheels = read(args.out.parent / "wheel_cache_manifest.json")
        check(job in matrix and wheels == read(HERE / supervisor.WHEELS) and not wheels["missing"],
              "Unexpected Room job or dependencies")
        result = execute(args.out.parent, job, fd, matrix)
        check(lease.require_inherited_lease() == fd, "Room worker lease changed")
    finally:
        sleep(4)
    checksum = sha256(json.dumps(result, sort_keys=True, allow_nan=False).encode()).hexdigest()
    write_report(args.out, dict(status="PASS", job=job, invariants=invariants(), runtime=metadata(),
                               dependency_inventory_sha=supervisor.hash_inventory(inventory()), result=result,
                               output_checksums={"result": checksum}))
    return 0


def summarize(results):
    full, cold, preview_result = results
    for row in (full, cold):
        sustained.verify_dispatch(row["telemetry"], "fixed", row["start"], row["end"])
    a, b = full["telemetry"], cold["telemetry"]
    check(len({r[k] for r in results for k in ("worker_pid", "cli_pid")}) == 6 and
          all(r["lease_inherited"] and r["returncode"] == 0 for r in results) and
          [row["mode"] for row in results] == ["full", "resume", "preview"] and
          (full["start"], cold["start"], full["end"], cold["end"]) == (0, 117, 241, 241) and
          full["exact_control"] and cold["exact_control"] and preview_result["exact_preview"] and
          full["checkpoint_sha256"] == cold["checkpoint_sha256"] == preview_result["checkpoint_sha256"] and
          full["preview_frame_sha256"] == cold["preview_frame_sha256"] == preview_result["frame_sha256"] and
          full["events"] == cold["events"] and [e["step"] for e in full["events"]] == [120, 240] and
          a["view_indices"][117:] == b["view_indices"] and a["step_outputs"] == b["step_outputs"] and
          [r for r in a["active_steps"] if r["step"] > 117] == b["active_steps"] and
          [i for i in a["pullback_steps"] if i > 117] == b["pullback_steps"],
          "Room continuation, edit, suffix trace or preview qualification incomplete")
    return dict(exact_gate=True, workers=results, exact_restart=True, exact_preview=True,
                source_image_reads=0, dev_reads=0, final_reads=0)


def main():
    cli = supervisor.parser()
    cli.add_argument("--cpu-preflight", action="store_true")
    args = cli.parse_args()
    check(not os.path.lexists(args.out), "Require a fresh report path")
    if args.worker:
        return worker(args)
    matrix = jobs(STAGE)
    if args.cpu_preflight:
        write_report(args.out, dict(status="PASS", phase=STAGE, jobs=matrix,
                                   source_sha256={name: digest(HERE / name) for name in SOURCES}))
        return 0
    rc, cpu, _ = command(["sysctl", "-n", "machdep.cpu.brand_string"], timeout=10)
    check(args.attest_m4 and args.resume_from is None and args.stop_after is None and rc == 0 and cpu.strip() == "Apple M4",
          "Require a fresh M4 matrix")

    def aggregate(rows, stage):
        check(stage == STAGE, "Unexpected phase")
        entries = sorted(indexed(rows, matrix).values(), key=lambda row: row["job"]["block"])
        return summarize([entry["result"] for entry in entries])

    with (patch.object(lease, "LEGACY", guard.LEGACY),
          patch.object(lease, "legacy_pids", guard.campaign_legacy_pids),
          patch.object(supervisor.admission, "CEILING", supervisor.GPU_CEILING),
          patch.object(supervisor.training_lease, "stable_gate", guard.admission)):
        return supervisor.campaign(args, STAGE, Path(__file__).name, lambda stage: matrix, aggregate, SOURCES)


if __name__ == "__main__":
    raise SystemExit(main())

