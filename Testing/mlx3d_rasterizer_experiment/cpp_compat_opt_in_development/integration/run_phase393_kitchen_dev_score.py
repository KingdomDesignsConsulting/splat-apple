"""Evaluate the independent Kitchen seed with the frozen Phase 392 scorer."""

from hashlib import sha256
import json
from math import isfinite
import os
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import phase191_training_lease as training_lease
import run_phase181_matched_capacity as admission
import run_phase376_directional_full_budget as previous
import run_phase392_kitchen_dev_score as scoring
from phase388_cold_restart import archived_supervisor, authenticated_workers
from phase393_kitchen_training import P392_SCORE_SHA, SEED, STAGE, WORKLOAD, fixture as new_fixture, prior_quality
from qualification_common import HERE, ROOT, command, digest, write_report
from run_phase192_training import digest_arrays
from run_phase231_foundation import campaign
from run_phase297_replay import check
from run_phase334_kitchen_final import GPU_CEILING, shared_admission

CONTRACT = "phase291_320/PHASE393_KITCHEN_SECOND_SEED_CONTRACT.md"
TRAINING_RUNNER = "run_phase393_kitchen_training.py"
SEED_PREPARATION = "prepare_phase393_kitchen_seed.py"
SCORER_SOURCE = "run_phase392_kitchen_dev_score.py"
SCORER_SHA = "db7ba1c611cc6a120a40e33df31a36c821e4acaa3d551345657f543c14dc0fcc"
PREVIOUS_INITIAL_SHA = "8815892af8717ac7966f6568ac70ece256754dac890bd279fae1309fc09f1ab1"
COMPANION_SHA = "61ec5441a5f526886a0624a6a7a39cf9c276edaa5975999a784efbf499b35f92"
COMPANION_MANIFEST_SHA = "06418f1200f98ad53764274f6830d65884738ffb73b3044199bc1cbe3d95b167"
SOURCES = tuple(dict.fromkeys((*scoring.SOURCES, CONTRACT, TRAINING_RUNNER, SEED_PREPARATION, SCORER_SOURCE,
                             "phase388_cold_restart.py", "phase393_kitchen_training.py", "run_phase192_training.py")))


def geometry(store, spec, prepared_sha):
    meta = scoring.read_json(store / "manifest.json", prepared_sha, scoring.ARCHIVE_LIMIT)
    raw = scoring.preview.read_verified(store / "geometry.npz", meta["geometry_sha256"],
                                        scoring.prepared_train.BUNDLE_LIMIT)
    return meta, scoring.read_geometry(raw, len(spec["views"]))


def seed_inputs():
    _, store, spec, fixture, fixture_sha = new_fixture()
    _, old_store, old_spec = previous.inputs()
    old_manifest, old_arrays = geometry(old_store, old_spec, previous.STORE)
    new_manifest, new_arrays = geometry(store, spec, fixture["prepared_sha256"])
    changes = {"seed", "sampler_order", "prepared_sha256"}
    check(spec.keys() == old_spec.keys() and all(spec[k] == old_spec[k] for k in spec.keys() - changes) and
          old_spec["seed"] == 20402 and spec["seed"] == fixture["seed"] == SEED and
          spec["sampler_order"] != old_spec["sampler_order"] and
          sorted(spec["sampler_order"]) == sorted(old_spec["sampler_order"]) and
          fixture["descriptor_sha256"] != previous.V4 and fixture["prepared_sha256"] != previous.STORE and
          fixture["source_descriptor_sha256"] == previous.V4 and fixture["source_prepared_sha256"] == previous.STORE and
          new_manifest["geometry_sha256"] == fixture["geometry_sha256"] != old_manifest["geometry_sha256"] and
          new_manifest["target_index_sha256"] == fixture["target_index_sha256"] == old_manifest["target_index_sha256"] and
          {k: v for k, v in new_manifest.items() if k != "geometry_sha256"} ==
          {k: v for k, v in old_manifest.items() if k != "geometry_sha256"} and
          all(new_arrays[key].tobytes() == old_arrays[key].tobytes() for key in ("W2C", "intrinsics")),
          "Second Kitchen seed changed cameras, target identity, or training configuration")
    fields = scoring.codec.FIELDS
    new_initial = {key: new_arrays[key] for key in fields}
    new_state = digest_arrays(np, new_initial.values())
    changed = [key for key in fields if new_initial[key].tobytes() != old_arrays[key].tobytes()]
    check(digest_arrays(np, (old_arrays[key] for key in fields)) == PREVIOUS_INITIAL_SHA and
          new_state != PREVIOUS_INITIAL_SHA and
          all(new_initial[key].shape == old_arrays[key].shape for key in fields) and
          changed == fixture["changed_parameter_fields"] == ["means", "sh_coeffs"],
          "Second Kitchen seed did not produce independent initialization")
    return SimpleNamespace(spec=spec, fixture=fixture, fixture_sha=fixture_sha, initial=new_initial, initial_state=new_state)


def companion(fixture):
    from prepare_phase392_kitchen_dev_quality import inputs

    folder = Path(os.environ["PHASE392_KITCHEN_COMPANION"]).resolve(strict=True)
    receipt, manifest = inputs(folder, COMPANION_SHA)
    check(receipt["descriptor_sha256"] == previous.V4 and receipt["prepared_sha256"] == previous.STORE and
          receipt["development_manifest_sha256"] == fixture["development_manifest_sha256"] == COMPANION_MANIFEST_SHA and
          fixture["development_companion_sha256"] == COMPANION_SHA and manifest["size"] == [640, 480] and
          receipt["protocol_sha256"] == fixture["protocol_sha256"] and
          all(receipt[key] == fixture[key] for key in ("normalized_dev_w2c_sha256", "normalized_dev_intrinsics_sha256")) and
          tuple(row["id"] for row in manifest["views"]) == scoring.VIEW_IDS,
          "The original Kitchen development targets or camera coordinates changed")
    return folder, manifest


def first_seed():
    job = prior_quality()
    check(job["descriptor_sha256"] == previous.V4 and job["prepared_sha256"] == previous.STORE and
          job["initial_state_sha256"] == PREVIOUS_INITIAL_SHA and
          job["companion_receipt_sha256"] == COMPANION_SHA and job["companion_manifest_sha256"] == COMPANION_MANIFEST_SHA,
          "The qualified Phase 392 first-seed anchor differs")


def training_archives(fixture, fixture_sha, initial_state):
    env = "PHASE393_TRAIN_REPORT"
    report_sha = os.environ["PHASE393_TRAIN_REPORT_SHA256"]
    report, directory = archived_supervisor(env, report_sha, STAGE, 6)
    manifest = report["manifest"]
    check(manifest["phase"] == STAGE and len(manifest["jobs"]) == 6 and report["matrix"]["exact_gate"] is True and
          report["matrix"]["development_reads"] == report["matrix"]["final_reads"] == 0 and
          CONTRACT in manifest["scripts"] and TRAINING_RUNNER in manifest["scripts"],
          "Expected exact six-worker training from the frozen Phase 393 contract")
    for name, expected in manifest["scripts"].items():
        source = (HERE / name).resolve(strict=True)
        check(source.is_relative_to(ROOT) and digest(source) == expected, "Archived training source differs")
    workers = authenticated_workers(report, directory, lambda job: job["workload"] == WORKLOAD)
    order = [(pair, position, route) for pair, routes in enumerate(scoring.ORDERS, 1)
             for position, route in enumerate(routes)]
    identity = previous.checkpoint_identity(fixture["descriptor_sha256"])
    archives = []
    for block, (entry, job, expected) in enumerate(zip(workers, manifest["jobs"], order, strict=True)):
        name = entry["name"]
        check(Path(name).name == name and entry["result"]["job"] == job and
              (job["pair"], job["position"], job["route"]) == expected and
              job["stage"] == STAGE and job["block"] == block and job["seed"] == SEED and
              job["fixture_receipt_sha256"] == fixture_sha and job["initial_state_sha256"] == initial_state and
              job["phase392_score_report_sha256"] == P392_SCORE_SHA and
              all(job[key] == fixture[key] for key in ("descriptor_sha256", "prepared_sha256", "geometry_sha256",
                  "target_index_sha256", "sampler_sha256", "phase331_worker_sha256")) and
              Path(entry["checkpoint"]["original"]).resolve(strict=True) == directory.resolve(strict=True),
              "Phase 393 worker order, fresh admission, or fixture identity differs")
        result = entry["result"]["result"]
        relative = result["archive_directory"]
        check(relative == f"{name}.archive", "Invalid training archive directory")
        folder = directory / relative
        check(folder.is_dir() and not folder.is_symlink(), "Missing private training archive")
        archive = scoring.read_json(folder / "archive.json", result["archive_sha256"], scoring.ARCHIVE_LIMIT)
        check(report["matrix"]["workers"][block] == result and result["fresh_second_seed"] is True and
              (block != 0 or report["matrix"]["baseline_archive_sha256"] == result["archive_sha256"]) and
              archive["phase"] == int(STAGE) and archive["scene"] == "kitchen" and
              archive["route"] == job["route"] and archive["identity"] == identity and archive["seed"] == SEED and
              archive["fixture_receipt_sha256"] == fixture_sha and
              all(archive[key] == fixture[key] for key in ("descriptor_sha256", "prepared_sha256", "geometry_sha256")) and
              archive["training_reads"] == scoring.STEPS[-1] and archive["rows"][0]["state_sha256"] == initial_state and
              archive["development_reads"] == archive["final_reads"] == result["development_reads"] == result["final_reads"] == 0 and
              all(archive[key] == result[key] for key in
                  ("rows", "training_seconds", "filter_setup_ns", "archive_capture_excluded_seconds")) and
              isfinite(result["wall_seconds"]) and
              archive["training_seconds"] + archive["archive_capture_excluded_seconds"] <= result["wall_seconds"] and
              tuple(row["step"] for row in archive["rows"]) == scoring.STEPS,
              "Independent Kitchen training archive identities, roles, or clock differ")
        archives.append(dict(pair=job["pair"], route=job["route"], path=folder, archive=archive,
                             archive_sha256=result["archive_sha256"], worker_sha256=entry["checkpoint"]["report_sha"],
                             worker_wall_seconds=result["wall_seconds"]))
    return report_sha, archives


def bind(seed):
    spec, fixture, fixture_sha = seed.spec, seed.fixture, seed.fixture_sha
    bundle, manifest = companion(fixture)
    for row in manifest["views"]:
        scoring.preview_descriptor(spec, row, fixture["descriptor_sha256"])
    report_sha, archives = training_archives(fixture, fixture_sha, seed.initial_state)
    checkpoints, arms, state = scoring.observations(archives, seed.initial)
    check(state == seed.initial_state, "Archived initialization digest differs")
    job = dict(stage=STAGE, kind="real", workload="kitchen-second-seed-dev-score", density="4096x640x480", block=0,
               mode="deduplicated-development", seed=SEED, gpu_ceiling=GPU_CEILING,
               descriptor_sha256=fixture["descriptor_sha256"], prepared_sha256=fixture["prepared_sha256"],
               companion_receipt_sha256=COMPANION_SHA, companion_manifest_sha256=COMPANION_MANIFEST_SHA,
               phase392_score_report_sha256=P392_SCORE_SHA,
               fixture_receipt_sha256=fixture_sha, training_report_sha256=report_sha, initial_state_sha256=state,
               checkpoint_sha256=list(checkpoints), arms=arms)
    return job, spec, bundle, manifest, seed.initial, checkpoints


def main():
    cli = scoring.parser()
    cli.add_argument("--cpu-preflight", action="store_true")
    args = cli.parse_args()
    if args.worker:
        scoring.require_inherited_lease()
    check(digest(HERE / SCORER_SOURCE) == SCORER_SHA, "Frozen development scoring implementation changed")
    first_seed()
    seed = seed_inputs()
    identity = SimpleNamespace(V4=seed.fixture["descriptor_sha256"], checkpoint_identity=previous.checkpoint_identity)
    # Reuse the frozen scorer's preview, metrics, worker safeguards and decision code.
    with patch.multiple(scoring, STAGE=STAGE, kitchen=identity, bind=lambda: bind(seed)):
        if args.worker:
            return scoring.worker(args)
        if args.cpu_preflight:
            write_report(args.out, dict(status="PASS", phase=STAGE, jobs=scoring.jobs(STAGE), development_target_reads=0))
            return 0
        check(args.attest_m4 and args.stop_after is None and args.resume_from is None,
              "Development scoring requires a fresh attested serial M4 worker")
        rc, cpu, _ = command(["sysctl", "-n", "machdep.cpu.brand_string"], timeout=10)
        check(rc == 0 and cpu.strip() == "Apple M4", "Verified Apple M4 host required")
        with (patch.object(admission, "CEILING", GPU_CEILING),
              patch.object(training_lease, "stable_gate", shared_admission)):
            return campaign(args, STAGE, Path(__file__).name, scoring.jobs, scoring.summarize, SOURCES)


if __name__ == "__main__":
    sys.exit(main())
