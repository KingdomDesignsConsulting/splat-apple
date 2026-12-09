"""Leased Room screen for backward and camera-order effects with sealed final views."""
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
from run_phase231_foundation import campaign
from run_phase261_integrated import SOURCES
from run_phase295_control import verify_sources
import run_phase296_camera_order as frozen
from run_phase297_replay import check
from run_phase323_population_resume import CANDIDATE, CANDIDATE_SHA

STAGE = "327"
SEEDS = (20402, 20403, 20404)
ORIGINAL, DERIVATIVE, SHUFFLE = "original-filename", "derivative-filename", "derivative-shuffle"
ARMS = (ORIGINAL, DERIVATIVE, SHUFFLE)
DOC = HERE / "phase291_320"
SPLIT = DOC / "phase325_room_metadata_split.json"
SPLIT_SHA = "adce91b1fb6ee72c700b60c729d5942db96ab9ceb0348292dbe07593f28f8952"
CONTRACT = "phase291_320/PHASE327_ROOM_THREE_ARM_CONTRACT.md"
PINS = {
    CANDIDATE: CANDIDATE_SHA,
    "run_phase296_camera_order.py": "cdfe8be4d26a381c1566464eeaeb17e4dbd8320ed094337040273de8b775b473",
    "analyze_phase296_pairs.py": "75f85e60485bea1064aa3d120ab42fca0b9f3d47a6b6ffd2b13de50b8eb5456d",
}


def inputset():
    base = Path(os.environ["ROOM_PHASE327_INPUTS"]).resolve(strict=True)
    expected = os.environ["ROOM_PHASE327_INPUTS_SHA256"]
    receipt = base / "receipt.json"
    check(digest(receipt) == expected, "Prepared Room input receipt differs")
    spec = json.loads(receipt.read_text())
    check(spec["phase"] == 327 and spec["status"] == "PASS" and spec["split_sha256"] == SPLIT_SHA
          and spec["final_reads"] == 0 and sorted(spec["bundles"]) == list(map(str, SEEDS)),
          "Unexpected prepared Room inputset")
    protocol = base / "protocol.json"
    check(digest(protocol) == spec["protocol_sha256"], "Prepared Room protocol differs")
    roles = {r["name"]: r["role"] for r in json.loads(SPLIT.read_text())["views"]}
    views = json.loads(protocol.read_text())["views"]
    check(len(views) == 311 and len({r["name"] for r in views}) == len(views)
          and {r["name"]: r["role"] for r in views} == roles
          and all(set(r) == {"name", "role"} for r in views if r["role"] == "final"),
          "Room participant or reserved view roles differ")
    return base, protocol, spec


def jobs(stage):
    verify_sources()
    check(stage == STAGE and digest(SPLIT) == SPLIT_SHA and
          all(digest(HERE / path) == sha for path, sha in PINS.items()), "Phase 327 source differs")
    _, _, spec = inputset()
    return [
        dict(stage=stage, kind="real", workload="room", density="4096x256x192", block=block,
             mode=arm, position=position, seed=seed, steps=600, gpu_ceiling=35,
             protocol_sha256=spec["protocol_sha256"], inputset_sha256=os.environ["ROOM_PHASE327_INPUTS_SHA256"],
             input_receipt_sha256=spec["bundles"][str(seed)]["receipt_sha256"],
             init_sha256=spec["bundles"][str(seed)]["initial_state_sha256"],
             cloud_sha256=spec["bundles"][str(seed)]["cloud_sha256"])
        for block, seed in enumerate(SEEDS)
        for position, arm in enumerate(ARMS[block:] + ARMS[:block])
    ]


def view_sets(protocol):
    views = json.loads(protocol.read_text())["views"]
    train = sorted((r for r in views if r["role"] == "train"), key=lambda r: r["name"])
    dev = sorted((r for r in views if r["role"] == "dev"), key=lambda r: r["name"])
    check(len(train) == 255 and len(dev) == 15, "Unexpected train and development populations")
    return train, dev


def prepared(np, job):
    from run_phase192_training import digest_arrays

    base, protocol, spec = inputset()
    folder = base / f'seed-{job["seed"]}'
    receipt, arrays = folder / "receipt.json", folder / "initial_state.npz"
    check(digest(receipt) == job["input_receipt_sha256"] and digest(arrays) == job["init_sha256"],
          "On-disk prepared Room input differs")
    record = json.loads(receipt.read_text())
    check(record["protocol_sha256"] == job["protocol_sha256"] and record["seed"] == job["seed"]
          and record["map_sha256"] == spec["map_sha256"] and record["train"] == 255
          and record["dev"] == 15 and record["selected"] == 4096 and record["size"] == [256, 192]
          and record["initial_state_sha256"] == job["init_sha256"] and record["final_reads"] == 0,
          "Unexpected prepared Room input")
    with np.load(arrays, allow_pickle=False) as payload:
        cloud = digest_arrays(np, [payload["landmark_ids"], payload["means"]])
    check(cloud == job["cloud_sha256"], "Prepared Room cloud differs")
    train, dev = view_sets(protocol)
    check(record["camera_order"] == [r["name"] for r in train+dev], "Room camera order differs")
    return folder, protocol, record


def cpu_preflight():
    import numpy as np

    _, protocol, _ = inputset()
    train, dev = view_sets(protocol)
    images = Path(os.environ["ROOM_IMAGES_2"])
    for r in train+dev:
        check(digest(images / r["name"]) == r["sha256"], "Room training or development image differs")
    rows = []
    for job in jobs(STAGE):
        _, _, record = prepared(np, job)
        mode = frozen.SHUFFLED if job["mode"] == SHUFFLE else frozen.SORTED
        order = frozen.schedule(np, list(range(255)), mode, job["seed"])
        check(order[90] == 90 and set(order[:90]) == set(range(90)), "Room sampler exposure differs")
        rows.append(dict(seed=job["seed"], arm=job["mode"], input_sha256=record["initial_state_sha256"],
                         continuation_view=train[order[90]]["name"]))
    return dict(status="PASS", scope="CPU fixture checks", verified_targets=len(train+dev), fixtures=rows)


def run_case(mx, np, job, out):
    import phase295_prepare_sh0
    from mlx_gs.training import practical_session
    from mlx_gs.training.deterministic_shape import DeterministicShapeSession

    folder, protocol, _ = prepared(np, job)

    def reuse_prepared(args, output):
        check(args.protocol == protocol and args.seed == job["seed"] and args.sparse == folder,
              "Frozen loop requested an unexpected Room preparation")
        for name in ("receipt.json", "initial_state.npz"):
            copyfile(folder / name, output / name)
        check(digest(output / "receipt.json") == job["input_receipt_sha256"]
              and digest(output / "initial_state.npz") == job["init_sha256"], "Room input copying changed bytes")

    session = practical_session.PracticalSession if job["mode"] == ORIGINAL else DeterministicShapeSession
    schedule = frozen.SHUFFLED if job["mode"] == SHUFFLE else frozen.SORTED
    images = os.environ["ROOM_IMAGES_2"]
    try:
        # The retained loop binds these symbols inside its isolated worker.
        with (
            patch.object(frozen, "PROTOCOL", protocol),
            patch.object(frozen, "PIN", job["protocol_sha256"]),
            patch.object(phase295_prepare_sh0, "prepare", reuse_prepared),
            patch.object(practical_session, "PracticalSession", session),
            patch.dict(os.environ, {"BONSAI_IMAGES_2": images, "TRAIN_ONLY_SPARSE": str(folder)}),
        ):
            result = frozen.train(mx, np, dict(job, mode=schedule), out)
    except AssertionError:
        endpoint = out.with_suffix(".endpoint.json")
        checkpoint = out.with_suffix(".private.splat")
        if not endpoint.is_file() or not checkpoint.is_file():
            raise
        traceback.print_exc()
        result = json.loads(endpoint.read_text())
        result.update(checkpoint_sha256=digest(checkpoint), continuation_pass=False)
    else:
        result["continuation_pass"] = True

    check(result["cloud_sha256"] == job["cloud_sha256"], "Room cloud identity changed at runtime")
    result["prepared_arrays_sha256"] = job["init_sha256"]
    return result


def worker(args):
    require_inherited_lease()
    job = json.loads(args.worker)
    check(job in jobs(STAGE), "Unexpected Room worker")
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
    output_checksums = {k: result[k] for k in ("checkpoint_sha256", "step600_state_sha256", "step601_state_sha256")
                        if k in result}
    write_report(args.out, dict(status="PASS", job=job, invariants=invariants(), runtime=metadata(),
                                dependency_inventory_sha=hash_inventory(inventory()), result=result,
                                output_checksums=output_checksums))


def contrast(seed, control, treatment):
    base, change = (arm["curve"][-1] for arm in (control, treatment))
    budget = min(base["observed_seconds"], change["observed_seconds"])
    return dict(seed=seed, control_continuation=control["continuation_pass"],
                treatment_continuation=treatment["continuation_pass"],
                endpoint_psnr_delta=change["metrics"]["psnr"] - base["metrics"]["psnr"],
                endpoint_ssim_delta=change["metrics"]["ssim"] - base["metrics"]["ssim"],
                elapsed_ratio=treatment["elapsed_seconds"] / control["elapsed_seconds"],
                common_seconds=budget, equal_time_psnr_delta=at_time(treatment, budget)-at_time(control, budget))


def gate(rows, *, minimum_psnr, minimum_time_psnr, maximum_elapsed):
    return dict(recovery=all(row["treatment_continuation"] for row in rows),
                endpoint_psnr=median(row["endpoint_psnr_delta"] for row in rows) >= minimum_psnr,
                endpoint_ssim=all(row["endpoint_ssim_delta"] >= -.005 for row in rows),
                elapsed=median(row["elapsed_ratio"] for row in rows) <= maximum_elapsed,
                equal_time_psnr=median(row["equal_time_psnr_delta"] for row in rows) >= minimum_time_psnr)


def summarize(rows, stage):
    grouped = {}
    for record in indexed(rows, jobs(stage)).values():
        job = record["job"]
        grouped.setdefault(job["seed"], {})[job["mode"]] = record["result"]
    contrasts = {"derivative": [], "shuffle": [], "combined": []}
    for seed, modes in sorted(grouped.items()):
        original, derivative, shuffled = (modes[arm] for arm in ARMS)
        check(all(original[key] == derivative[key] == shuffled[key] for key in (
            "identity", "cloud_sha256", "prepared_arrays_sha256", "initial")), "Three-arm input differs")
        first, middle, last = (row["sampler"] for row in (original, derivative, shuffled))
        check(first["counts_through_600"] == middle["counts_through_600"] == last["counts_through_600"]
              and first["step601_view"] == middle["step601_view"] == last["step601_view"]
              and first["indices_sha256"] == middle["indices_sha256"] != last["indices_sha256"],
              "Room exposure or schedule treatment differs")
        contrasts["derivative"].append(contrast(seed, original, derivative))
        contrasts["shuffle"].append(contrast(seed, derivative, shuffled))
        contrasts["combined"].append(contrast(seed, original, shuffled))
    gates = {
        "derivative": gate(contrasts["derivative"], minimum_psnr=-.30, minimum_time_psnr=-.30, maximum_elapsed=1.15),
        "shuffle": gate(contrasts["shuffle"], minimum_psnr=.30, minimum_time_psnr=0., maximum_elapsed=1.05),
        "combined": gate(contrasts["combined"], minimum_psnr=.30, minimum_time_psnr=0., maximum_elapsed=1.05),
    }
    gates["shuffle"]["recovery"] &= all(row["control_continuation"] for row in contrasts["shuffle"])
    return dict(contrasts=contrasts, gates=gates, nomination_pass=all(ok for trial in gates.values() for ok in trial.values()))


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
        *SOURCES, CONTRACT, *PINS, "prepare_phase327_room_inputs.py", "run_phase295_control.py", "run_phase297_replay.py",
        "run_phase323_population_resume.py", "phase295_prepare_sh0.py", "run_phase181_matched_capacity.py",
        "phase291_320/control_pins.json", "phase291_320/wheels.json", "phase291_320/phase325_room_metadata_split.json",
    )))
