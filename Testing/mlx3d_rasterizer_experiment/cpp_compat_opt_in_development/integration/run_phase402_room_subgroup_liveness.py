"""Confirm the frozen tile-liveness experiment on authentic Room states."""

import sys
from pathlib import Path
from unittest.mock import patch

from phase147_evidence import indexed
import phase388_cold_restart as recovery
import phase398_compact_loss_profile as compact
import run_phase398_compact_loss_profile as profile_runner
import run_phase401_kitchen_subgroup_liveness as engine
from qualification_common import HERE, command, digest, write_report


STAGE = "402"
WORKLOAD = "room-tile-liveness"
CONTRACT = "phase291_320/PHASE402_ROOM_SUBGROUP_LIVENESS_CONTRACT.md"
KITCHEN_SCRIPT = "run_phase401_kitchen_subgroup_liveness.py"
P398_SHA = "f1eaaf60f8aaeac2b9f3bf1996b0e09c288ce05b0a4f28dd79d3596e14a96504"
P401_SHA = "8acf1ed239cb376ca07d32ae3e9dcd8a5cc3d9afc9b5fb5797742ae717b8412f"
SOURCES = tuple(dict.fromkeys((CONTRACT, KITCHEN_SCRIPT, *engine.SOURCES, *profile_runner.SOURCES)))
RUN_FROZEN_PROOF = engine.execute


def bindings():
    from mlx_gs.training import practical_checkpoint as codec

    kitchen, private = recovery.archived_supervisor("PHASE402_P401_REPORT", P401_SHA, "401", 1)
    kitchen_job, = kitchen["manifest"]["jobs"]
    precedent, = recovery.authenticated_workers(kitchen, private, lambda job: job == kitchen_job)
    result = kitchen["matrix"]
    proof = engine.candidate.cpu_preflight()
    engine.check(
        kitchen_job["scene"] == "kitchen" and kitchen_job["workload"] == engine.WORKLOAD and
        kitchen_job["tile_source_sha256"] == proof["candidate_tile_sha256"] and
        kitchen_job["liveness_source_sha256"] == proof["liveness_shader_sha256"] and
        result == precedent["result"]["result"] and result["disposition"] == "PASS" and
        all(result[key] for key in ("exact_gate", "opportunity_gate", "cost_gate")) and
        all(digest(HERE / name) == kitchen["manifest"]["scripts"][name]
            for name in (KITCHEN_SCRIPT, *engine.candidate.SOURCES)),
        "Frozen Phase 401 shader, admission, or Kitchen qualification differs",
    )

    _, expected_job = compact.binding("room")
    supervisor, directory = recovery.archived_supervisor("PHASE402_P398_ROOM_REPORT", P398_SHA, "398", 1)
    worker, = recovery.authenticated_workers(supervisor, directory, lambda job: job == expected_job)
    native = supervisor["matrix"]
    engine.check(
        supervisor["manifest"]["jobs"] == [expected_job] and native == worker["result"]["result"] and
        native["scene"] == "room" and native["exact_gate"] and native["next_focus"] == "loss_and_image_vjp" and
        native["compact_loss_sha256"] == recovery.CANDIDATE_SHA and
        all(digest(HERE / name) == supervisor["manifest"]["scripts"][name]
            for name in (*profile_runner.SOURCES, "run_phase398_compact_loss_profile.py")),
        "The authenticated Phase 398 Room compact-loss profile differs",
    )
    source, store, spec, identity, old_job, expected, p383_paths, _ = engine.profile.prior_binding("room")
    retained = directory / "profile-room.private"
    checkpoints = {}
    for row, control in zip(native["cases"], expected["cases"], strict=True):
        case = row["case"]
        full, instrumented = (retained / f"{case}-{route}.splat" for route in ("full", "instrumented"))
        engine.check(
            case == control["case"] and row["camera"] == control["camera"] and
            row["exact_phase383"] and row["detached_loss_cotangent_exact"] and
            row["output_signatures"] == control["output_signatures"] and
            engine.cost.compare_checkpoints(codec, {"baseline": full, "fork": instrumented},
                                            identity, control["output_signatures"]) ==
            row["checkpoint_sha256"] == control["checkpoint_sha256"] == digest(p383_paths[case]),
            "Frozen Room checkpoint, camera, or output signatures differ",
        )
        checkpoints[case] = full

    provenance = dict(
        phase398_report_sha256=P398_SHA, phase398_worker_sha256=worker["checkpoint"]["report_sha"],
        phase401_report_sha256=P401_SHA, phase401_worker_sha256=precedent["checkpoint"]["report_sha"],
        room_profile_leader=native["next_focus"],
        room_raster_backward_ms={row["case"]: row["diagnostic_stages"]["raster_backward"]["median_ms"]
                                 for row in native["cases"]},
    )
    return source, store, spec, identity, old_job, expected, checkpoints, provenance


def jobs(stage):
    *_, old, expected, _, provenance = bindings()
    proof = engine.candidate.cpu_preflight()
    engine.check(stage == STAGE and engine.GPU_CEILING == 15 and len(expected["cases"]) == 2,
                 "Unexpected confirmation stage, GPU ceiling, or cases")
    return [dict(old, stage=stage, workload=WORKLOAD, mode="deterministic-tile-only", block=0,
                 phase398_report_sha256=provenance["phase398_report_sha256"],
                 phase398_worker_sha256=provenance["phase398_worker_sha256"],
                 phase401_report_sha256=provenance["phase401_report_sha256"],
                 phase401_worker_sha256=provenance["phase401_worker_sha256"],
                 tile_source_sha256=proof["candidate_tile_sha256"], liveness_source_sha256=proof["liveness_shader_sha256"])]


def execute(mx, job, directory):
    directory = Path(directory)
    inherited = directory / "kitchen-liveness.private"
    private = directory / "room-liveness.private"
    engine.check(not inherited.exists() and not private.exists(), "Expected a fresh Room witness directory")
    with patch.object(engine, "inputs", bindings):
        try:
            result = RUN_FROZEN_PROOF(mx, job, directory)
        finally:
            if inherited.exists():
                inherited.rename(private)
    engine.check(result["scene"] == "kitchen" and result["prepared_target_reads"] == 2 and
                 result["attribution"]["room_profile_leader"] == "loss_and_image_vjp",
                 "Unexpected frozen measurement engine result")
    return dict(result, scene="room", artifact_subdirectory=private.name)


def main():
    cli = engine.parser()
    cli.add_argument("--cpu-preflight", action="store_true")
    args = cli.parse_args()
    if args.worker:
        with (patch.object(engine, "jobs", jobs), patch.object(engine, "STAGE", STAGE),
              patch.object(engine, "execute", execute)):
            return engine.worker(args)
    matrix = jobs(STAGE)
    if args.cpu_preflight:
        write_report(args.out, dict(status="PASS", phase=STAGE, jobs=matrix, candidate=engine.candidate.cpu_preflight(),
                                    source_sha256={name: digest(HERE / name) for name in SOURCES}, image_reads=0))
        return 0
    engine.check(args.resume_from is None and args.stop_after is None, "Expected a fresh Room liveness experiment")
    rc, cpu, _ = command(["sysctl", "-n", "machdep.cpu.brand_string"], timeout=10)
    engine.check(rc == 0 and cpu.strip() == "Apple M4", "Verified Apple M4 host required")

    def summarize(rows, stage):
        engine.check(stage == STAGE, "Phase 402 worker stage differs")
        result, = indexed(rows, matrix).values()
        return result["result"]

    with (patch.object(engine.admission, "CEILING", engine.GPU_CEILING),
          patch.object(engine.training_lease, "stable_gate", engine.shared_admission)):
        return engine.campaign(args, STAGE, Path(__file__).name, lambda stage: matrix, summarize, SOURCES)


if __name__ == "__main__":
    sys.exit(main())
