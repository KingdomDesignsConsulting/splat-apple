"""Fresh guarded Room training, independent prefix, cold recovery and preview."""
from contextlib import redirect_stdout
from hashlib import sha256
import json
import os
from pathlib import Path
import runpy
import sys
from unittest.mock import patch

# The observed public CLI is launched with -E -m from the active tree.
sys.path.insert(0, str(Path(__file__).resolve().parent))

import phase140_gpu_lease as lease
import phase412_gpu_admission as guard
import run_phase231_foundation as foundation
import run_phase380_directional_room_restart as room
from qualification_common import HERE, command, digest, write_report
from run_phase164_dense import memory
from run_phase297_replay import check
from run_phase337_prepared_process_restart import child, read

STAGE = "468"
MODULE = room.OBSERVER_MODULE.split(".phase291_320.")[0] + ".run_phase468_room_reconstruction"
ROUTES = (room.OBSERVER_MODULE, room.MODULE, room.MODULE, "mlx_gs.preview_checkpoint")
CACHE = 6 * 2**30
CONTROL = "phase291_320/phase380_directional_room_restart_readback.json"
CONTROL_SHA = "945ccbbc1d1b458c4cba1071b587468fee36e5f98e630e2b40bca712282eb10d"
# Sorted manifest.scripts of the independently verified Phase 380 campaign.
ORIGINAL_SHA = "729d08dcb2deac534fda1c0b0db68bff0cf76cee07bbc6c48fbfc5af843ba635"
ORIGINAL = (*foundation.SOURCES, *room.EXTRA_SOURCES, room.CONTRACT, room.PREFLIGHT,
            room.OBSERVER, room.FIXTURE, "prepare_phase380_directional_room.py",
            "phase291_320/phase376_count_active_updates.py", "run_phase380_directional_room_restart.py",
            "run_phase337_prepared_process_restart.py", "../../../../mlx_gs/training/practical_checkpoint.py",
            *(f"../../../../{key}" for key in room.PINS), "phase147_evidence.py", "run_phase154_policy_comparison.py",
            "../../../../mlx_gs/renderer/experimental_m4.py", "run_phase140_143.py", "phase140_gpu_lease.py",
            "phase138_checkpoint.py", "qualification_common.py", "experimental_adaptive_sort.py",
            "bench_phase49_breakdown.py", "run_phase124_api_contract.py")
PREP_SHA = "6bf915cd9d996e212b4b594ae9184641ee909ae2d8caf251741bb068889f48f2"
SOURCES = tuple(dict.fromkeys((*ORIGINAL, Path(__file__).name, CONTROL, "phase291_320/PHASE461_475_CONTRACT.md",
                              "prepare_phase461_room.py", "phase463_pose.py", "phase295_prepare_sh0.py",
                              "prepare_phase341_kitchen_streamed.py", "prepare_phase358_room_reliability.py",
                              "phase291_320/phase358_room_cpu_readback.json", "run_phase164_dense.py", "run_phase231_foundation.py", "run_phase343_keyfix_training.py",
                              "phase412_gpu_admission.py", "run_phase407_subgroup_profile.py", *guard.profile.SOURCES)))


def sources():
    hashes = {key: digest(HERE / key) for key in SOURCES}
    old = {key: hashes[key] for key in ORIGINAL}
    check(len(old) == 55 and sha256(json.dumps(old, sort_keys=True).encode()).hexdigest() == ORIGINAL_SHA and
          hashes[CONTROL] == CONTROL_SHA and hashes[room.PREFLIGHT] == room.PREFLIGHT_SHA,
          "Phase 380 sources or independent control changed")
    return hashes


def preparation():
    folder = Path(os.environ["PHASE380_ROOM_FIXTURE"])
    report = folder.parent / "report.json"
    check(folder.name == "directional" and folder.resolve(strict=True) == folder and not report.is_symlink()
          and digest(report) == os.environ["PHASE468_PREP_SHA256"] == PREP_SHA, "Fresh Room preparation differs")
    proof = read(report)
    pose = proof["pose"]
    descriptor, storage, _ = room.inputs()
    check(proof["phase"] == 461 and proof["status"] == pose["status"] == "PASS" and
          proof["staged_train_reads"] == proof["registered_training_views"] == pose["cameras"] == 251 and
          pose["max_angle_deg"] <= 1 and pose["max_median_px"] <= 3 and pose["min_positive"] >= .9 and
          proof["training_updates"] == proof["development_reads"] == proof["final_reads"] == proof["omitted_train_reads"] == 0 and
          proof["phase380_receipt_sha256"] == room.FIXTURE_SHA and
          proof["descriptor_sha256"] == digest(descriptor) == room.V4 and
          proof["prepared_sha256"] == digest(storage / "manifest.json") == room.STORE and
          proof["optimizer_and_lineage"] == "fresh" and proof["target_shards"] == 16,
          "Room preparation, pose or training role coverage differs")


def jobs(stage):
    check(stage == STAGE, "Wrong Room stage")
    return [dict(job, stage=STAGE, preparation_sha256=PREP_SHA) for job in read(HERE / room.PREFLIGHT)["jobs"]]


def host(step):
    with redirect_stdout(sys.stderr):
        return dict(step=step, **guard.host_guard())


def observe(block, path, argv):
    fd = lease.require_inherited_lease()
    check(0 <= block < 4 and not os.path.lexists(path), "Unexpected observer request")
    start, end = room.SCHEDULE[block]
    route = ROUTES[block]
    hosts = [host(start)]
    import mlx.core as mx
    from mlx_gs.training.deterministic_shape_directional import DirectionalShapeSession

    mx.set_cache_limit(CACHE)
    original = DirectionalShapeSession.step
    samples = []

    def step(session, target, camera):
        result = original(session, target, camera)
        i = session.steps
        check(i == start + len(samples) + 1 and i <= end, "Unexpected Room update")
        samples.append(dict(step=i, **memory(mx)))
        if i % 20 == 0 and i < end:
            hosts.append(host(i))
        return result

    with (patch.object(DirectionalShapeSession, "step", step), patch.object(sys, "argv", [route, *argv])):
        try:
            runpy.run_module(route, run_name="__main__", alter_sys=True)
        except SystemExit as exc:
            if exc.code != 0:
                raise
    hosts.append(host(end))
    check(lease.require_inherited_lease() == fd and len(samples) == end - start and
          mx.set_cache_limit(CACHE) == CACHE, "Room CLI resource configuration or exposure changed")
    write_report(path, dict(module=route, pid=os.getpid(), host=hosts, allocator=samples,
                            cache_limit_bytes=CACHE, final_memory=memory(mx)))


def validate(block, trace, pid):
    start, end = room.SCHEDULE[block]
    hosts, samples = trace["host"], trace["allocator"]
    check(trace["module"] == ROUTES[block] and trace["pid"] == pid and trace["cache_limit_bytes"] == CACHE and
          [row["step"] for row in hosts] == [start, *(i for i in range(start + 1, end) if i % 20 == 0), end] and
          all(row["thermal"] and 20 <= row["free_memory_pct"] <= 100 and row["legacy_workers"] == [] for row in hosts)
          and [row["step"] for row in samples] == list(range(start + 1, end + 1)) and
          all(0 <= row["active"] <= row["peak"] and row["cache"] >= 0 and row["rss"] > 0 and
              row["active"] + row["cache"] <= 13 * 2**30 for row in [*samples, trace["final_memory"]]),
          "Room resource trace changed")


def guarded_child(directory, name, fd, module, argv):
    job, = [j for j in room.jobs(STAGE) if room.label(j) == name]
    block = job["block"]
    check(module == ROUTES[block], "Unexpected public CLI")
    trace = directory / f"{name}.resources.json"
    run = child(directory, name, fd, MODULE, ["--observe", str(block), str(trace.resolve()), *argv])
    resources = read(trace)
    validate(block, resources, run["cli_pid"])
    return dict(run, resources=resources, resources_sha256=digest(trace))


def summarize(rows, stage):
    matrix = room.summarize(rows, stage)
    ref = matrix["reference"]
    prefix, recovered, preview = matrix["literal"]
    control = read(HERE / CONTROL)
    for index, result in enumerate((ref, prefix, recovered, preview)):
        validate(index, result["resources"], result["cli_pid"])
    check(digest(HERE / CONTROL) == CONTROL_SHA and
          ref["checkpoint_sha256"] == recovered["checkpoint_sha256"] == preview["checkpoint_sha256"] ==
          control["checkpoint_sha256"] and ref["events"] == control["events"] and
          ref["preview_frame_sha256"] == preview["preview_frame_sha256"] == control["internal_frame_sha256"] and
          ref["preview_interactions"] == recovered["preview_interactions"] == control["preview_interactions"] and
          all(0 < r["preview_interactions"] <= 2_000_000 for r in (ref, prefix, recovered)) and
          preview["png_sha256"] == control["preview_png_sha256"] and
          preview["decoded_rgb_sha256"] == control["preview_decoded_rgb_sha256"] and
          all(ref["directional_telemetry"][key] == value for key, value in control["telemetry"].items()),
          "Fresh training, edits, directional work or preview departed from Phase 380")
    return dict(matrix, exact_phase380=True, literal_cli_processes=0, observed_cli_processes=4)


def main():
    if sys.argv[1:2] == ["--observe"]:
        return observe(int(sys.argv[2]), Path(sys.argv[3]), sys.argv[4:])
    parser = room.parser()
    parser.add_argument("--cpu-preflight", action="store_true")
    args = parser.parse_args()
    check(not os.path.lexists(args.out) and args.resume_from is None and args.stop_after is None and
          (args.worker or args.reference is None), "Require fresh private paths and four new jobs")
    hashes = sources()
    preparation()
    old = read(HERE / room.PREFLIGHT)
    check(old["jobs"] == room.jobs("380"), "Frozen Room matrix changed")
    if args.cpu_preflight:
        check(not args.attest_m4 and not args.worker, "CPU only")
        with patch.object(room, "write_report") as capture:
            room.cpu_preflight(args)
        capture.assert_called_once_with(args.out, old)
        write_report(args.out, dict(old, phase=STAGE, jobs=jobs(STAGE), preparation_sha256=PREP_SHA,
                                    source_sha256=hashes))
        return 0
    with patch.multiple(room, STAGE=STAGE, jobs=jobs, child=guarded_child):
        if args.worker:
            check(read(args.out.parent / "manifest.json")["scripts"] == hashes, "Worker source manifest differs")
            return room.worker(args)
        rc, cpu, _ = command(["sysctl", "-n", "machdep.cpu.brand_string"], timeout=10)
        check(args.attest_m4 and rc == 0 and cpu.strip() == "Apple M4", "Require an attested Apple M4")
        with (patch.object(lease, "LEGACY", guard.LEGACY),
              patch.object(lease, "legacy_pids", guard.campaign_legacy_pids),
              patch.object(room.admission, "CEILING", room.GPU_CEILING),
              patch.object(room.training_lease, "stable_gate", guard.admission)):
            return room.campaign(args, STAGE, Path(__file__).name, room.jobs, summarize, SOURCES)


if __name__ == "__main__":
    raise SystemExit(main())

