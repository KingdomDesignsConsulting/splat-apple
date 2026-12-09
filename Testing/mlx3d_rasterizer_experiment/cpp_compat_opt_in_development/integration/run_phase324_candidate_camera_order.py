"""Rerun the frozen Phase 296 schedule comparison with the Phase 321 trainer."""
import json
import os
from pathlib import Path
from shutil import copyfile
from statistics import median
import sys
from time import sleep
import traceback
from unittest.mock import patch

from analyze_phase296_pairs import at_time
from phase138_checkpoint import hash_inventory
from phase140_gpu_lease import require_inherited_lease
from phase147_evidence import indexed
from qualification_common import HERE, ROOT, digest, invariants, inventory, metadata, write_report
from run_phase164_dense import parser
from run_phase192_training import digest_arrays
from run_phase231_foundation import campaign
from run_phase261_integrated import SOURCES
from run_phase295_control import PIN, PROTOCOL
from run_phase296_camera_order import SHUFFLED, SORTED, jobs as schedule_jobs, schedule, train
from run_phase297_replay import check
from run_phase317_318_frozen import BASE, DOC, PREFIX, RECEIPTS, jobs as frozen_jobs
from run_phase323_population_resume import CANDIDATE, CANDIDATE_SHA

STAGE = "324"
CONTRACT = "phase291_320/PHASE324_CANDIDATE_CAMERA_ORDER_CONTRACT.md"
PINS = {
    CANDIDATE: CANDIDATE_SHA,
    "run_phase296_camera_order.py": "cdfe8be4d26a381c1566464eeaeb17e4dbd8320ed094337040273de8b775b473",
    "analyze_phase296_pairs.py": "75f85e60485bea1064aa3d120ab42fca0b9f3d47a6b6ffd2b13de50b8eb5456d",
}


def jobs(stage):
    check(stage == STAGE and all(digest(HERE / path) == sha for path, sha in PINS.items()),
          "Unexpected stage or source identity")
    originals = {job["seed"]: job for job in frozen_jobs("318")}
    return [
        dict(job, stage=stage, candidate_sha256=CANDIDATE_SHA,
             input_receipt_sha256=RECEIPTS[job["block"]],
             cloud_sha256=originals[job["seed"]]["hashes"]["cloud"],
             original_endpoint_sha256=originals[job["seed"]]["hashes"]["endpoint"])
        for job in schedule_jobs("296")
    ]


def prepared(np, job):
    folder = BASE / "prepared-inputs" / f'p295-center-{job["seed"]}'
    receipt, arrays = folder / "receipt.json", folder / "initial_state.npz"
    check(digest(receipt) == job["input_receipt_sha256"], "Original preparation receipt differs")
    record = json.loads(receipt.read_text())
    check(digest(arrays) == record["initial_state_sha256"] and record["protocol_sha256"] == PIN
          and record["seed"] == job["seed"] and record["final_reads"] == 0
          and record["train"] == 255 and record["dev"] == 15, "Original preparation no longer matches")
    with np.load(arrays, allow_pickle=False) as prepared_arrays:
        check(digest_arrays(np, [prepared_arrays["landmark_ids"], prepared_arrays["means"]]) == job["cloud_sha256"],
              "Initial point cloud differs")
    endpoint = PREFIX / f'real_bonsai_4096x256x192_{job["block"]}_dynamic-frozen.endpoint.json'
    check(digest(endpoint) == job["original_endpoint_sha256"], "Original Phase 295 endpoint differs")
    return folder, record, json.loads(endpoint.read_text())["identity"]


def cpu_preflight():
    import numpy as np

    root = Path(os.environ["BONSAI_IMAGES_2"])
    views = [row for row in json.loads(PROTOCOL.read_text())["views"] if row["role"] in ("train", "dev")]
    views.sort(key=lambda row: (row["role"] != "train", row["name"]))
    check(len(views) == 270, "Unexpected train/dev cohort")
    for row in views:
        check(digest(root / row["name"]) == row["sha256"], "Original train/dev target differs")
    fixtures = []
    for job in jobs(STAGE):
        _, receipt, _ = prepared(np, job)
        check(receipt["camera_order"] == [row["name"] for row in views], "Prepared view order differs")
        order = schedule(np, list(range(255)), job["mode"], job["seed"])
        check(order[90] == 90 and set(order[:90]) == set(range(90)), "Unexpected camera schedule")
        fixtures.append(dict(seed=job["seed"], mode=job["mode"], initial_state_sha256=receipt["initial_state_sha256"],
                             cloud_sha256=job["cloud_sha256"], continuation_view=views[90]["name"]))
    return dict(status="PASS", scope="CPU input and schedule checks", fixtures=fixtures, verified_targets=len(views))


def run_case(mx, np, job, out):
    import phase295_prepare_sh0
    from mlx_gs.training import practical_session
    from mlx_gs.training.deterministic_shape import DeterministicShapeSession

    bundle, receipt, original_identity = prepared(np, job)

    def reuse_prepared(args, output):
        check(args.protocol == PROTOCOL and args.seed == job["seed"] and args.sparse == bundle,
              "Frozen schedule requested unexpected initialization")
        for name in ("receipt.json", "initial_state.npz"):
            copyfile(bundle / name, output / name)
        check(digest(output / "receipt.json") == job["input_receipt_sha256"]
              and digest(output / "initial_state.npz") == receipt["initial_state_sha256"],
              "Prepared input changed while copying")

    try:
        # The frozen loop imports these symbols on entry. Both substitutions
        # are process-local to the exclusive supervisor's disposable worker.
        with patch.object(practical_session, "PracticalSession", DeterministicShapeSession),                 patch.object(phase295_prepare_sh0, "prepare", reuse_prepared),                 patch.dict(os.environ, {"TRAIN_ONLY_SPARSE": str(bundle)}):
            result = train(mx, np, job, out)
    except AssertionError:
        endpoint, checkpoint = out.with_suffix(".endpoint.json"), out.with_suffix(".private.splat")
        if not endpoint.is_file() or not checkpoint.is_file():
            raise
        # The frozen loop writes both only after the full trajectory.
        # Preserve its continuation assertion and proceed to the other seeds.
        traceback.print_exc()
        result = json.loads(endpoint.read_text())
        result.update(checkpoint_sha256=digest(checkpoint), continuation_pass=False)
    else:
        result["continuation_pass"] = True

    check(result["identity"] == original_identity and result["cloud_sha256"] == job["cloud_sha256"],
          "Training/evaluation input differs from the original Phase 295 fixture")
    result["prepared_arrays_sha256"] = receipt["initial_state_sha256"]
    return result


def worker(args):
    require_inherited_lease()
    job = json.loads(args.worker)
    check(job in jobs(STAGE), "Unexpected worker")
    actual = json.loads((args.out.parent / "wheel_cache_manifest.json").read_text())
    expected = json.loads((DOC / "wheels.json").read_text())
    check(actual == expected and not actual["missing"], "Isolated wheels differ")
    sys.path.insert(0, str(ROOT))
    import mlx.core as mx
    import numpy as np

    mx.set_cache_limit(6 * 2**30)
    try:
        result = run_case(mx, np, job, args.out)
    finally:
        sleep(4)
    write_report(args.out, dict(
        status="PASS", job=job, invariants=invariants(), runtime=metadata(),
        dependency_inventory_sha=hash_inventory(inventory()), result=result,
        output_checksums={key: result[key] for key in (
            "checkpoint_sha256", "step600_state_sha256", "step601_state_sha256") if key in result},
    ))


def summarize(rows, stage):
    paired = {}
    for record in indexed(rows, jobs(stage)).values():
        job = record["job"]
        paired.setdefault(job["seed"], {})[job["mode"]] = record["result"]

    pairs = []
    for seed, modes in sorted(paired.items()):
        control, candidate = modes[SORTED], modes[SHUFFLED]
        check(all(control[key] == candidate[key] for key in (
            "identity", "cloud_sha256", "prepared_arrays_sha256", "initial")), "Paired training inputs differ")
        a, b = control["sampler"], candidate["sampler"]
        check(a["counts_through_600"] == b["counts_through_600"]
              and a["step601_view"] == b["step601_view"] and a["indices_sha256"] != b["indices_sha256"],
              "Paired exposure or treatment differs")
        control_end, candidate_end = control["curve"][-1], candidate["curve"][-1]
        common = min(control_end["observed_seconds"], candidate_end["observed_seconds"])
        pairs.append(dict(
            seed=seed, control_continuation=control["continuation_pass"], shuffle_continuation=candidate["continuation_pass"],
            endpoint_psnr_delta=candidate_end["metrics"]["psnr"] - control_end["metrics"]["psnr"],
            endpoint_ssim_delta=candidate_end["metrics"]["ssim"] - control_end["metrics"]["ssim"],
            elapsed_ratio=candidate["elapsed_seconds"] / control["elapsed_seconds"],
            common_seconds=common, equal_time_psnr_delta=at_time(candidate, common) - at_time(control, common),
        ))
    gates = dict(
        recovery=all(row["control_continuation"] and row["shuffle_continuation"] for row in pairs),
        endpoint_psnr=median(row["endpoint_psnr_delta"] for row in pairs) >= .30,
        endpoint_ssim=all(row["endpoint_ssim_delta"] >= -.005 for row in pairs),
        elapsed=median(row["elapsed_ratio"] for row in pairs) <= 1.05,
        equal_time_psnr=median(row["equal_time_psnr_delta"] for row in pairs) >= 0,
    )
    return dict(pairs=pairs, gates=gates, screen_pass=all(gates.values()))


if __name__ == "__main__":
    cli = parser()
    cli.add_argument("--cpu-preflight", action="store_true")
    args = cli.parse_args()
    if args.worker:
        sys.exit(worker(args))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.cpu_preflight:
        write_report(args.out, cpu_preflight())
        sys.exit(0)
    sys.exit(campaign(args, STAGE, Path(__file__).name, jobs, summarize, (
        *SOURCES, CONTRACT, *PINS, "run_phase295_control.py", "run_phase297_replay.py",
        "run_phase317_318_frozen.py", "run_phase323_population_resume.py", "phase295_prepare_sh0.py",
        "run_phase164_dense.py", "run_phase181_matched_capacity.py", "run_phase261_integrated.py",
        "phase291_320/bonsai_protocol.json", "phase291_320/control_pins.json", "phase291_320/wheels.json",
        "phase291_320/phase295_review/physical_audit.json", "phase291_320/PHASE317_318_CONTRACT.md",
    )))
