"""Read the archived Phase 393 retry as a fresh-start Kitchen endpoint oracle."""

from hashlib import sha256
import os
from pathlib import Path
from struct import pack
from unittest.mock import patch

import phase393_kitchen_training as second
from qualification_common import HERE, digest
from run_phase297_replay import check
from run_phase337_prepared_process_restart import read

P393_SHA = "e768794adbdc78ffe3e6248f674846abea94b60f91c074a2f5bdd16a825c5d37"
FIXTURE_SHA = "fe0d1ee0038510e89e8dc089d00b07d8ba5d4e0a640e1c23ba113620982de3ca"
V4 = "102474d2c88110cbf67faf3d6f4ff09ee4fcc7a5605743f4aed8d93980aeddb3"
STORE = "1dd1e57ea6fb8b0d1266795f7e4ced34ac8286cfc9c8d0975b1ddc171fe95785"
CHECKPOINT_SHA = "0e57280d0ddc0563b0d5cf79710de6be0dd735f0d1d57da3d84288f0d49db629"
SOURCES = ("phase406_kitchen_controls.py", *second.SOURCES)
TRACE = ("view_indices", "active_steps", "pullback_steps")
kitchen = second.kitchen


def references():
    report, directory = second.recovery.archived_supervisor("PHASE406_P393_TRAIN_REPORT", P393_SHA, "393", 6)
    check(Path(report["artifacts"]).resolve(strict=True) == directory and
          report["lock_events"][-1]["event"] == "owner_closed" and
          all(digest(HERE / name) == value for name, value in report["manifest"]["scripts"].items()),
          "Phase 393 original campaign, closure or sources differ")
    workers = second.recovery.authenticated_workers(report, directory, lambda job: job["workload"] == second.WORKLOAD)
    matrix = second.summarize([w["result"]["result"] for w in workers])
    check(matrix == report["matrix"] and matrix["exact_gate"], "Phase 393 retry matrix differs")
    with patch.dict(os.environ, PHASE393_KITCHEN_SEED_SHA256=FIXTURE_SHA):
        descriptor, storage, spec, fixture, _ = second.fixture()
    row = workers[1]
    job, result = row["result"]["job"], row["result"]["result"]
    endpoint = directory / (row["name"] + ".private")
    trace_path = directory / (row["name"] + ".telemetry.json")
    check(job["mode"] == "p1-loss-three" and job["seed"] == 20403 and
          job["descriptor_sha256"] == fixture["descriptor_sha256"] == V4 and
          job["prepared_sha256"] == fixture["prepared_sha256"] == STORE and
          job["fixture_receipt_sha256"] == FIXTURE_SHA and
          digest(endpoint / "receipt.json") == result["receipt_sha256"] and
          digest(trace_path) == result["telemetry_sha256"], "Phase 393 compact control binding differs")
    with second.bound_kitchen(descriptor, storage, spec, fixture):
        receipt, _, _ = kitchen.read_training(endpoint, spec, kitchen.checkpoint_identity(V4), 0, 600, None,
                                              result["wall_seconds"])
    trace = read(trace_path)
    check(trace == result["telemetry"] and trace["view_indices"] == receipt["view_indices"] and
          len(trace["active_steps"]) == len(trace["pullback_steps"]) == 19 and
          result["checkpoint_sha256"] == receipt["checkpoint_sha256"] == CHECKPOINT_SHA and
          sha256(pack("<f", receipt["last_loss"])).hexdigest() == result["last_loss_sha256"] and
          receipt["events"] == result["events"] and receipt["preview_frame_sha256"] == result["preview_frame_sha256"],
          "Phase 393 endpoint or telemetry differs")
    return descriptor, storage, endpoint, trace


def compare(endpoint, telemetry):
    """Compare the entire receipt except the clock. No signed intermediate oracle exists."""
    _, _, reference, trace = references()
    expected, actual = (read(path / "receipt.json") for path in (reference, endpoint))
    check(actual == dict(expected, training_seconds=actual["training_seconds"]) and
          digest(endpoint / "preview.json") == expected["preview_descriptor_sha256"] and
          digest(endpoint / "model.splat") == CHECKPOINT_SHA and
          telemetry["start"] == 0 and telemetry["end"] == 600 and
          all(telemetry[key] == trace[key] for key in TRACE),
          "Installed Kitchen endpoint, exposure, edits or directional trace differs")
    identity = kitchen.checkpoint_identity(V4)
    (ha, a), (hb, b) = (kitchen.codec.load(path / "model.splat", identity) for path in (reference, endpoint))
    check(ha == hb and len(a) == 19 and a.keys() == b.keys() and
          all(a[key].shape == b[key].shape and a[key].dtype == b[key].dtype and
              a[key].tobytes() == b[key].tobytes() for key in a), "Installed Kitchen checkpoint fields differ")
    return dict(exact_phase393=True, checkpoint_fields=len(a), checkpoint_sha256=CHECKPOINT_SHA,
                exposures=len(trace["view_indices"]), sampler_wraps=600 // expected["training_views"],
                edit_steps=[event["step"] for event in expected["events"]], active_steps=len(trace["active_steps"]),
                pullbacks=len(trace["pullback_steps"]), preview_frame_sha256=actual["preview_frame_sha256"],
                last_loss_sha256=sha256(pack("<f", actual["last_loss"])).hexdigest())
