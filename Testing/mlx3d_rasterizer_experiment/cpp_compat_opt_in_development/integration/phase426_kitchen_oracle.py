"""Authenticate the published Kitchen development score lookup without opening target images."""

import argparse
from copy import deepcopy
from hashlib import sha256
import json
import os
from pathlib import Path
from unittest.mock import patch

import phase388_cold_restart as recovery
import phase392_kitchen_training as training
import phase393_kitchen_training as second
import phase406_kitchen_controls as control
import run_phase392_kitchen_dev_score as scorer
from qualification_common import HERE, ROOT, digest, write_report
from run_phase297_replay import check
from run_phase337_prepared_process_restart import read

RESULTS = ROOT / "results/phase291-320"
PINS = {
    20402: ("392", "phase392-kitchen-training-20261211-203633-retry.json",
            "a5d20273063947347bd107387c3c2b3ab65acba985893eadea26aeb5abab7ea1",
            "phase392-kitchen-score-20261211-204440.json",
            "df1203456b52d42b4a37f0c28b3cce9c8a7595a940f89e77426887c1a859dc01"),
    20403: ("393", "phase393-kitchen-training-20261211-222706-readback-retry.json", control.P393_SHA,
            "phase393-kitchen-score-20261211-223418.json",
            "031265497a5d353d1b681aa3e76be445774860324db6e21c8a5ad73ce62abaeb"),
}
COMPANION = "61ec5441a5f526886a0624a6a7a39cf9c276edaa5975999a784efbf499b35f92"
CONTRACT = "phase291_320/PHASE426_430_KITCHEN_QUALITY_CONTRACT.md"
SOURCES = tuple(dict.fromkeys((Path(__file__).name, CONTRACT, "run_phase392_kitchen_dev_score.py",
                              "run_phase393_kitchen_dev_score.py", *control.SOURCES, *scorer.SOURCES)))
kitchen = training.kitchen


def fingerprint(data):
    return sha256(json.dumps(data, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()).hexdigest()


def archived(path, expected, phase, count):
    with patch.dict(os.environ, P426_RETAINED=str(path)):
        report, folder = recovery.archived_supervisor("P426_RETAINED", expected, phase, count)
    rows = recovery.authenticated_workers(report, folder, lambda job: True)
    check(report["lock_events"][-1]["event"] == "owner_closed" and
          Path(report["artifacts"]).resolve(strict=True) == folder and
          all(digest(HERE / name) == value for name, value in report["manifest"]["scripts"].items()) and
          [r["result"]["job"] for r in rows] == report["manifest"]["jobs"] and
          all(Path(r["checkpoint"]["original"]).resolve(strict=True) == folder and
              r["result"]["dependency_inventory_sha"] == report["runtime_dependency_sha256"] for r in rows),
          "Retained source, dependencies, worker identities or closure differ")
    return report["matrix"], folder, rows


def fixture(seed):
    if seed == 20402:
        with patch.dict(os.environ, PHASE376_INPUT_ROOT=str(RESULTS),
                        PHASE376_DESCRIPTOR=str(RESULTS / "phase376-directional-full-budget-fixture-20261209-180126/descriptor.json")):
            descriptor, storage, spec = kitchen.inputs()
        return descriptor, storage, spec, dict(descriptor_sha256=kitchen.V4, prepared_sha256=kitchen.STORE)
    check(seed == 20403, "Unsupported seed")
    with patch.dict(os.environ, PHASE393_KITCHEN_SEED=str(RESULTS / "phase393-kitchen-seed20403-20261211-222259"),
                    PHASE393_KITCHEN_SEED_SHA256=control.FIXTURE_SHA):
        return second.fixture()[:4]


def validate_scores(scores, identities):
    check(len(scores) == len(identities) == len(set(identities)) == 11 and set(scores) == set(identities),
          "Unexpected score identities")
    means = {}
    for step, key in zip(scorer.STEPS, identities, strict=True):
        score = scores[key]
        means[key] = scorer.aggregate(score["per_view"])
        check(score["step"] == step and all(means[key][metric] == score[metric] for metric in ("psnr", "ssim")) and
              all(0 <= row["interactions"] <= 2_000_000 for row in score["per_view"]),
              "Score step, metrics or interaction count differs")
    return means


def negative_tests(scores, ids):
    tests = []
    for case in ("order", "digest", "missing-view", "mse", "aggregate"):
        copy, keys = deepcopy(scores), list(ids)
        row = copy[ids[4]]
        if case == "order":
            keys[1], keys[2] = keys[2], keys[1]
        elif case == "digest":
            keys[0] = "0" * 64
        elif case == "missing-view":
            row["per_view"].pop()
        elif case == "mse":
            row["per_view"][0]["mse"] += .01
        else:
            row["ssim"] += .01
        try:
            validate_scores(copy, keys)
        except ValueError:
            tests.append(case)
        else:
            raise AssertionError(f"Accepted altered oracle {case}")
    return tests


def oracle(seed):
    phase, train_path, train_sha, score_path, score_sha = PINS[seed]
    matrix, root, workers = archived(RESULTS / train_path, train_sha, phase, 6)
    score, folder, (worker,) = archived(RESULTS / score_path, score_sha, phase, 1)
    job = worker["result"]["job"]
    journal = folder / "development-scores.jsonl"
    rows = [json.loads(line) for line in journal.read_bytes().splitlines()]
    scores = {r.pop("score_id"): r for r in rows}
    identities = [job["initial_state_sha256"], *job["checkpoint_sha256"]]
    check(digest(journal) == score["score_sha256"] and len(rows) == 11 and scores == score["scores"] and
          score == worker["result"]["result"] and job["seed"] == seed and
          job["training_report_sha256"] == train_sha and job["companion_receipt_sha256"] == COMPANION and
          matrix["exact_gate"] and score["unique_checkpoints"] == 10 and
          score["development_target_reads"] == 12 and score["training_target_reads"] == score["final_image_reads"] == 0,
          "Scorer journal, training binding or companion differs")
    means = validate_scores(scores, identities)
    check(scorer.quality_decision(job["arms"], means) == score["quality"] and
          score["quality"]["crossing_step"] == 240 and score["quality"]["speed_gate"],
          "Historical decision cannot be reproduced")
    descriptor, storage, spec, receipt = fixture(seed)
    with second.bound_kitchen(descriptor, storage, spec, receipt):
        initial = training.initial_state(descriptor, storage)
        check(spec["seed"] == seed and job["descriptor_sha256"] == kitchen.V4 and
              job["prepared_sha256"] == kitchen.STORE and initial["state_sha256"] == identities[0],
              "Training fixture or initial parameters differ")
        for arm, row in zip(job["arms"], workers, strict=True):
            metadata, result = row["result"]["job"], row["result"]["result"]
            directory = root / (row["name"] + ".archive")
            check(digest(directory / "archive.json") == result["archive_sha256"] == arm["archive_sha256"] and
                  arm["worker_sha256"] == row["checkpoint"]["report_sha"] and
                  [obs["score_id"] for obs in arm["observations"]] == identities and
                  metadata["descriptor_sha256"] == kitchen.V4 and metadata["prepared_sha256"] == kitchen.STORE and
                  metadata["initial_state_sha256"] == identities[0] and result["checkpoint_sha256"] == identities[-1],
                  "Archive to scoring link differs")
            check([r["checkpoint_sha256"] for r in result["rows"][1:]] == identities[1:],
                  "Unexpected scored training history")
        reference = workers[1]
        path = root / (reference["name"] + ".archive")
        saved = reference["result"]["result"]
        envelope = (training if seed == 20402 else second).read_archive(path, reference["result"]["job"], initial)
        check(envelope["rows"] == saved["rows"] and saved["route"] == "loss-three",
              "Retained compact checkpoint sequence differs")
    proof = dict(seed=seed, train_sha256=train_sha, score_sha256=score_sha, journal_sha256=digest(journal),
                 companion_sha256=COMPANION, companion_manifest_sha256=job["companion_manifest_sha256"],
                 descriptor_sha256=job["descriptor_sha256"], prepared_sha256=job["prepared_sha256"],
                 initial_state_sha256=identities[0], identities=identities, means=means,
                 score_fingerprint=fingerprint(scores), threshold=score["quality"]["threshold"],
                 crossing_step=240, negative_refusals=negative_tests(scores, identities))
    return proof, scores, saved, path


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    check(not os.path.lexists(args.out), "Fresh output required")
    seeds = [oracle(seed)[0] for seed in PINS]
    check(seeds[0]["companion_manifest_sha256"] == seeds[1]["companion_manifest_sha256"] and
          set(seeds[0]["identities"]).isdisjoint(seeds[1]["identities"]), "Unexpected cross-seed identities")
    write_report(args.out, dict(phase=426, status="PASS", seeds=seeds, image_reads=0,
                                oracle_sha256=fingerprint(seeds), source_sha256=digest(Path(__file__))))


if __name__ == "__main__":
    main()
