"""Replay just the six Kitchen qualification arms needed for time-matched archives."""

from contextlib import contextmanager
import inspect
import json
import math
import os
from pathlib import Path
from statistics import median
import sys
from time import perf_counter, sleep
from unittest.mock import patch

from phase138_checkpoint import hash_inventory
from phase140_gpu_lease import require_inherited_lease
from phase147_evidence import indexed
import phase191_training_lease as training_lease
from qualification_common import HERE, ROOT, digest, invariants, inventory, metadata, write_report
import run_phase181_matched_capacity as admission
from run_phase192_training import digest_arrays
from run_phase231_foundation import campaign
import run_phase327_room_three_arm as room
import run_phase331_kitchen_three_arm as kitchen

STAGE = "332"
ARMS = (room.ORIGINAL, room.SHUFFLE)
GPU_CEILING = 15
STEPS = tuple(range(60, 601, 60))
READBACK = "phase291_320/phase331_kitchen_three_arm_readback.json"
CONTRACT = "phase291_320/PHASE332_KITCHEN_ARCHIVE_REPLAY_CONTRACT.md"
PINS = {
    **kitchen.PINS,
    "run_phase331_kitchen_three_arm.py": "4aa5accc2c6c0439284b3efcb251f838ca37fb05859589faea1fdea1150a1276",
    "run_phase181_matched_capacity.py": "0faac0a9094332cf017e0fa395936382464651d5d258476609216e8a81362dd0",
    READBACK: "b87769f88928baa348bf01bb9468d56cbf007e64e02a5515a8ae959b534381fb",
}
OBSERVATION = "                              observed_seconds=perf_counter()-start,metrics=metrics))"


def parent_jobs():
    return [j for j in kitchen.jobs(kitchen.STAGE) if j["mode"] in ARMS]


def parent():
    room.check(all(digest(HERE / name) == sha for name, sha in PINS.items()),
               "Pinned replay source or readback differs")
    readback = json.loads((HERE / READBACK).read_text())
    path = Path(os.environ["KITCHEN_PHASE331_REPORT"]).resolve(strict=True)
    room.check(digest(path) == readback["report_sha256"], "Original Phase 331 supervisor report differs")
    raw = json.loads(path.read_text())
    room.check(raw["phase"] == kitchen.STAGE and raw["status"] == "PASS" and raw["reused"] == 0 and
               raw["executed_verified"] == len(raw["workers"]) == 9, "Original matrix is incomplete")
    room.check(readback["screen"]["nomination_pass"], "Phase 331 nomination failed")
    _, _, inputs = kitchen.inputset()
    room.check(readback["inputset_sha256"] == os.environ["KITCHEN_PHASE331_INPUTS_SHA256"]
               and readback["protocol_sha256"] == inputs["protocol_sha256"],
               "Phase 331 replay must use the original inputset")
    directory = path.with_name(path.stem + "_artifacts")
    cells = {}
    for job in parent_jobs():
        seed, arm = job["seed"], job["mode"]
        public, = [r for r in readback["workers"] if (r["seed"], r["mode"]) == (seed, arm)]
        item, = [r for r in raw["workers"] if r["result"]["job"] == job]
        worker_path = directory / (item["name"] + ".json")
        room.check(Path(item["name"]).name == item["name"] and digest(worker_path) == public["worker_sha256"],
                   "Original Phase 331 worker report differs")
        worker = json.loads(worker_path.read_text())
        checkpoint = worker_path.with_suffix(".private.splat")
        room.check(worker == item["result"] and worker["status"] == "PASS" and
                   worker["result"]["continuation_pass"] and
                   digest(checkpoint) == worker["result"]["checkpoint_sha256"] == public["checkpoint_sha256"],
                   "Original worker or checkpoint identity differs")
        cells[seed, arm] = (worker["result"], public["worker_sha256"])
    budgets = {r["seed"]: r["common_seconds"] for r in readback["screen"]["contrasts"]["combined"]}
    for seed in room.SEEDS:
        expected = min(cells[seed, arm][0]["curve"][-1]["observed_seconds"] for arm in ARMS)
        room.check(math.isfinite(expected) and expected > 0 and budgets[seed] == expected,
                   "Original matched time budget differs")
    return cells, budgets, readback["report_sha256"]


def jobs(stage):
    room.check(stage == STAGE, "Wrong archive replay stage")
    cells, budgets, report_sha = parent()
    return [
        dict(job, stage=stage, gpu_ceiling=GPU_CEILING, phase331_report_sha256=report_sha,
             phase331_worker_sha256=cells[job["seed"], job["mode"]][1],
             budget_seconds=budgets[job["seed"]])
        for job in parent_jobs()
    ]


class TrainingClock:
    """Remove synchronous instrumentation time from the reference clock."""

    def __init__(self, now=perf_counter):
        self.now = now
        self.excluded = 0.0

    def __call__(self):
        return self.now() - self.excluded

    @contextmanager
    def pause(self):
        start = self.now()
        try:
            yield
        finally:
            self.excluded += self.now() - start


def instrumented_train(archive_snapshot, clock):
    # Change only a single statement at the pinned loop's completed observation.
    frozen = room.frozen
    source_path = HERE / "run_phase296_camera_order.py"
    room.check(digest(source_path) == PINS[source_path.name], "Frozen observation loop changed")
    source = inspect.getsource(frozen.train)
    room.check(source.count(OBSERVATION) == 1, "Frozen observation insertion point changed")
    source = source.replace(OBSERVATION, OBSERVATION + "\n"
                            "            archive_snapshot(session, curve[-1])", 1)
    namespace = dict(vars(frozen), archive_snapshot=archive_snapshot, perf_counter=clock)
    exec(compile(source, str(source_path), "exec"), namespace)
    return namespace["train"]


def archive_path(out, step):
    return out.with_suffix(f".step{step}.private.splat")


def checkpoint_state(np, arrays, step):
    from mlx_gs.training.practical_checkpoint import FIELDS

    values = [arrays[f"parameter_{key}"] for key in FIELDS]
    values.extend(arrays[f"{moment}_{key}"] for key in FIELDS for moment in ("m", "v"))
    values.extend(np.array(step, dtype=np.uint64) for _ in FIELDS)
    values.extend(arrays[key] for key in ("ids", "parents", "score", "observations"))
    return digest_arrays(np, values)


def initial_archive(np, job):
    from mlx_gs.training.practical_checkpoint import FIELDS

    folder, _, _ = kitchen.prepared(np, job)
    path = folder / "initial_state.npz"
    with np.load(path, allow_pickle=False) as arrays:
        state_sha = digest_arrays(np, [arrays[key] for key in FIELDS])
    return dict(step=0, observed_seconds=0.0, checkpoint_sha256=digest(path), state_sha256=state_sha)


def archive_case(mx, np, job, out):
    from mlx_gs.training import practical_checkpoint

    cells, _, report_sha = parent()
    original, worker_sha = cells[job["seed"], job["mode"]]
    room.check(worker_sha == job["phase331_worker_sha256"] and report_sha == job["phase331_report_sha256"],
               "Wrong Phase 331 parent")
    archive = []
    clock = TrainingClock()

    def snapshot(session, observation):
        with clock.pause():
            step, seconds = observation["step"], observation["observed_seconds"]
            room.check(len(archive) < len(STEPS) and step == session.steps == STEPS[len(archive)]
                       and math.isfinite(seconds) and seconds > 0
                       and (not archive or seconds > archive[-1]["observed_seconds"]),
                       "Snapshot step or monotonic observed time differs")
            path = archive_path(out, step)
            session.save(path)
            header, arrays = practical_checkpoint.load(path, session.identity)
            room.check(header["steps"] == step and header["runtime"]["seed"] == job["seed"]
                       and header["runtime"]["sampler_order"] == list(session.sampler_order)
                       and header["population"] == len(session.ids), "Snapshot runtime does not match live model")
            state_sha = checkpoint_state(np, arrays, step)
            room.check(state_sha == digest_arrays(np, room.frozen.state(session)),
                       "Snapshot tensors do not match live model")
            room.frozen.memory(mx)
            archive.append(dict(step=step, observed_seconds=seconds, checkpoint_sha256=digest(path),
                                state_sha256=state_sha))

    # Phase 327 binds protocol and backend inside run_case. Compile the
    # instrumented loop only when those scoped bindings are already active.
    def archived_train(mx, np, inner_job, worker_out):
        with patch.object(room.frozen, "train", frozen_train):
            replay = instrumented_train(snapshot, clock)
        return replay(mx, np, inner_job, worker_out)

    frozen_train = room.frozen.train
    with kitchen.kitchen_inputs(), patch.object(room.frozen, "train", archived_train):
        result = room.run_case(mx, np, job, out)

    room.check(len(archive) == len(STEPS) and result["curve"] and
               [(r["step"], r["observed_seconds"]) for r in archive] ==
               [(r["step"], r["observed_seconds"]) for r in result["curve"]] and
               archive[-1]["checkpoint_sha256"] == result["checkpoint_sha256"] and
               archive[-1]["state_sha256"] == result["step600_state_sha256"] and
               math.isfinite(result["elapsed_seconds"]) and
               archive[-1]["observed_seconds"] <= result["elapsed_seconds"],
               "Archive observations or final bytes differ from the replay endpoint")
    room.check(all(result[key] == original[key] for key in ("identity", "sampler", "initial",
                                                            "cloud_sha256", "prepared_arrays_sha256")),
               "Replay inputs, initial evaluation or sampler differs from Phase 331")
    result.update(archive=[initial_archive(np, job), *archive], archive_capture_excluded_seconds=clock.excluded,
                  phase331_worker_sha256=worker_sha,
                  phase331_endpoint_state_sha256=original["step600_state_sha256"],
                  endpoint_state_exact=result["step600_state_sha256"] == original["step600_state_sha256"],
                  endpoint_diagnostic_delta={metric: result["curve"][-1]["metrics"][metric] -
                                             original["curve"][-1]["metrics"][metric]
                                             for metric in ("psnr", "ssim")})
    return result


def worker(args):
    require_inherited_lease()
    job = json.loads(args.worker)
    room.check(job in jobs(STAGE), "Unexpected archive worker job")
    actual = json.loads((args.out.parent / "wheel_cache_manifest.json").read_text())
    expected = json.loads((room.DOC / "wheels.json").read_text())
    room.check(actual == expected and not actual["missing"], "Isolated wheels differ")
    sys.path.insert(0, str(ROOT))
    import mlx.core as mx
    import numpy as np

    mx.set_cache_limit(6*2**30)
    try:
        result = archive_case(mx, np, job, args.out)
    finally:
        sleep(4)
    checksums = {str(row["step"]): row["checkpoint_sha256"] for row in result["archive"]}
    write_report(args.out, dict(status="PASS", job=job, invariants=invariants(), runtime=metadata(),
                                dependency_inventory_sha=hash_inventory(inventory()), result=result,
                                output_checksums=checksums))


def at_budget(result, budget):
    eligible = [row for row in result["archive"] if row["observed_seconds"] <= budget]
    return eligible[-1] if eligible else None


def summarize(rows, stage):
    grouped = {}
    for record in indexed(rows, jobs(stage)).values():
        job = record["job"]
        grouped.setdefault(job["seed"], {})[job["mode"]] = (job, record["result"])
    pairs = []
    for seed, modes in sorted(grouped.items()):
        budget = modes[room.ORIGINAL][0]["budget_seconds"]
        selections = {}
        for arm, (job, result) in modes.items():
            room.check(job["budget_seconds"] == budget, "Asymmetric matched budget")
            selected = at_budget(result, budget)
            if selected is not None:
                metrics = result["initial"] if selected["step"] == 0 else next(
                    row["metrics"] for row in result["curve"] if row["step"] == selected["step"])
                selections[arm] = dict(selected, development={k: metrics[k] for k in ("psnr", "ssim")})
        complete = set(selections) == set(ARMS)
        psnr_delta = (selections[room.SHUFFLE]["development"]["psnr"] -
                      selections[room.ORIGINAL]["development"]["psnr"]) if complete else None
        elapsed_ratio = modes[room.SHUFFLE][1]["elapsed_seconds"] / modes[room.ORIGINAL][1]["elapsed_seconds"]
        pairs.append(dict(seed=seed, budget_seconds=budget, arms=selections, development_psnr_delta=psnr_delta,
                          elapsed_ratio=elapsed_ratio))
    matched = all(pair["development_psnr_delta"] is not None for pair in pairs)
    deltas = [p["development_psnr_delta"] for p in pairs] if matched else []
    median_ratio = median(pair["elapsed_ratio"] for pair in pairs)
    return dict(pairs=pairs, median_elapsed_ratio=median_ratio, gates=dict(
        complete_matched_archives=matched,
        same_run_continuation=all(result["continuation_pass"] for modes in grouped.values()
                                  for _, result in modes.values()),
        combined_endpoint_exact=all(modes[room.SHUFFLE][1]["endpoint_state_exact"] for modes in grouped.values()),
        elapsed=median_ratio <= 1.05,
    ), median_development_equal_time_psnr_delta=median(deltas) if matched else None)


def main():
    parser = room.parser()
    parser.add_argument("--cpu-preflight", action="store_true")
    args = parser.parse_args()
    if args.worker:
        return worker(args)
    if args.cpu_preflight:
        import numpy as np
        from mlx_gs.training import practical_checkpoint

        room.check(not args.out.exists(), "Preflight output already exists")
        cases = jobs(STAGE)
        originals, budgets, _ = parent()
        instrumented_train(None, TrainingClock())
        with kitchen.kitchen_inputs(), patch.object(room, "jobs", lambda _: cases):
            verified = room.cpu_preflight()
        original_path = Path(os.environ["KITCHEN_PHASE331_REPORT"]).resolve(strict=True)
        directory = original_path.with_name(original_path.stem + "_artifacts")
        for row in json.loads(original_path.read_text())["workers"]:
            job = row["result"]["job"]
            if job["mode"] in ARMS:
                expected, _ = originals[job["seed"], job["mode"]]
                checkpoint = directory / (row["name"] + ".private.splat")
                header, arrays = practical_checkpoint.load(checkpoint, expected["identity"])
                room.check(header["steps"] == 600 and
                           checkpoint_state(np, arrays, 600) == expected["step600_state_sha256"],
                           "Original checkpoint state checksum differs")
        write_report(args.out, dict(status="PASS", jobs=cases, budgets=budgets, prepared=verified,
                                    initial_archives={seed: initial_archive(np, next(
                                        job for job in cases if job["seed"] == seed)) for seed in room.SEEDS}))
        return 0
    room.check(args.resume_from is None and args.stop_after is None, "Replay must be one fresh complete matrix")

    def shared_admission(*arguments, **options):
        try:
            return admission.stable_gate(*arguments, **options)
        except RuntimeError as exc:
            if str(exc) != "GPU admission did not obtain two consecutive readings at or below 35%":
                raise
            raise RuntimeError(f"GPU admission did not obtain two consecutive readings at or below {GPU_CEILING}%") from exc

    with (patch.object(admission, "CEILING", GPU_CEILING),
          patch.object(training_lease, "stable_gate", shared_admission)):
        return campaign(args, STAGE, Path(__file__).name, jobs, summarize, (
            *room.SOURCES, CONTRACT, *PINS, kitchen.CONTRACT, "run_phase295_control.py", "run_phase297_replay.py",
            "run_phase323_population_resume.py", "phase291_320/control_pins.json", "phase291_320/wheels.json",
            "phase291_320/phase328_kitchen_metadata_split.json",
        ))


if __name__ == "__main__":
    sys.exit(main())
