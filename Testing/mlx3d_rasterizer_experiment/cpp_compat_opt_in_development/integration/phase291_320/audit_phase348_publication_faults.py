"""Independently read back Phase 348 process-death and recovery artifacts."""
import argparse
from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path
import signal
import sys


ROOT = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(ROOT))
from mlx_gs.training import practical_checkpoint as codec


PHASE345 = "ec96225b2c22c04446c34bac7429471da9d67db728aea8bf5fb100fe44e531bf"
DESCRIPTOR = "5dc50b6827fbea825dc6cff9c778f6ba7e483ca6311f6106780c66f9b3a10dcb"
IDENTITY = "deterministic-sh0-keyfix-v2:" + DESCRIPTOR
MODES = ("control", "before-marker", "after-marker", "recovery")
FILES = {"model.splat", "preview.json", "receipt.json"}


def check(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def observed(directory, expected):
    files = list(directory.iterdir())
    check({file.name for file in files} == expected and all(file.is_file() and not file.is_symlink() for file in files),
          "Unexpected public artifacts")
    return {file.name: digest(file) for file in files}


def logged_io(directory, name, row, stdout_suffix=".stdout.log"):
    stdout = directory / (name + stdout_suffix)
    stderr = directory / (name + ".stderr.log")
    check(digest(stdout) == row["stdout_sha256"] and digest(stderr) == row["stderr_sha256"],
          "Subprocess output digest mismatch")
    return stdout.read_bytes(), stderr.read_bytes()


def audit(report_path, archive_path):
    report = read(report_path)
    archive = read(archive_path)
    check(digest(archive_path) == PHASE345 and archive["status"] == "PASS", "Archived Phase 345 differs")
    check(report["phase"] == "348" and report["status"] == "PASS" and report["reused"] == 0 and
          report["executed_verified"] == 4, "Phase 348 did not complete four fresh workers")
    artifacts = report_path.with_name(report_path.stem + "_artifacts")
    phase345_artifacts = archive_path.with_name(archive_path.stem + "_artifacts")
    original = phase345_artifacts / "real_kitchen_4096x640x480_0_reference.private"
    before = phase345_artifacts / "real_kitchen_4096x640x480_1_before-edit.private"
    original_receipt, before_receipt = (read(folder / "receipt.json") for folder in (original, before))
    archive_rows = archive["matrix"]["rows"]
    for item, row in zip((original, before), archive_rows[:2], strict=True):
        public = observed(item, FILES)
        check(public["model.splat"] == row["checkpoint_sha256"] and public["receipt.json"] == row["receipt_sha256"]
              and public["preview.json"] == row["preview_descriptor_sha256"], "Archived Phase 345 output differs")
    locks = report["lock_events"]
    check([event["event"] for event in locks] == ["acquired", "owner_closed"] and
          locks[0]["pid"] == locks[1]["pid"], "Lease ownership differs")
    acquire, closed = [datetime.fromisoformat(event["utc"]) for event in locks]
    check(len(report["workers"]) == len(report["gpu_gate_attempts"]) == 4, "Worker or gate count differs")
    min_free = 100
    peak = 0
    rows, models, receipts = [], {}, {}
    pid_sets = (set(), set())
    valid = None
    previous = acquire
    for index, (mode, worker, attempts) in enumerate(zip(MODES, report["workers"], report["gpu_gate_attempts"], strict=True)):
        name = worker["name"]
        check(name == f"real_corrected-publication-fault_4096x640x480_{index}_{mode}", "Unexpected worker label")
        checkpoint = read(artifacts / (name + ".checkpoint.json"))
        worker_report = read(artifacts / (name + ".json"))
        check(checkpoint == worker["checkpoint"] and worker_report == worker["result"] and
              checkpoint["job"] == worker_report["job"] and checkpoint["job"]["mode"] == mode and
              checkpoint["job"]["phase345_sha256"] == PHASE345 and checkpoint["returncode"] == 0 and
              checkpoint["manifest"] == report["manifest"] and worker_report["status"] == "PASS" and
              digest(artifacts / (name + ".json")) == checkpoint["report_sha"] and
              digest(artifacts / (name + ".log")) == checkpoint["log_sha"], "Worker report or log binding differs")
        gate = checkpoint["gate"]
        samples = gate["confirmations"]
        first, second = [datetime.fromisoformat(value["utc"]) for value in samples]
        completed = datetime.fromisoformat(checkpoint["completed_utc"])
        check(gate["ceiling"] == 15 and gate["attempts"] == attempts and samples == attempts[-2:] and
              all(value["status"] == "PASS" and 0 <= value["utilization_pct"] <= 15 for value in samples) and
              (second-first).total_seconds() >= 2.0 and previous < first < second <= completed < closed and
              20 <= checkpoint["free_memory_pct"] <= 100, "Admission record violates the fixed policy")
        previous = completed
        peak = max(peak, *(sample["utilization_pct"] for sample in samples))
        min_free = min(min_free, checkpoint["free_memory_pct"])
        result = worker_report["result"]
        expected_code = -signal.SIGKILL if mode in MODES[1:3] else 0
        check(result["lease_inherited"] and result["returncode"] == expected_code and
              result["rss_bytes"] > 0 and result["wall_seconds"] > 0, "Unexpected child execution")
        pid_sets[0].add(result["worker_pid"])
        pid_sets[1].add(result["cli_pid"])
        suffix = ".stdout.log" if expected_code else ".stdout.json"
        stdout, stderr = logged_io(artifacts, name, result, stdout_suffix=suffix)
        check(not stderr, "Unexpected subprocess stderr")
        directory = artifacts / (name + ".private")
        public = observed(directory, FILES - {"receipt.json"} if mode == "before-marker" else FILES)
        check(public == result["public_sha256"] and result["receipt_committed"] == (mode != "before-marker"),
              "Recorded publication members differ")
        spec = read(directory / "preview.json")
        header, arrays = codec.load(directory / "model.splat", IDENTITY)
        step = 121 if mode == "recovery" else 120
        check(header["steps"] == step and header["population"] == 4096 and
              header["runtime"]["edits"] == 1 and header["runtime"]["next_id"] == 4299 and len(arrays) == 19 and
              spec["checkpoint_sha256"] == public["model.splat"] and spec["identity"] == IDENTITY and
              spec["renderer"] == "bounded-sh0-keyfix-v2", "Authenticated checkpoint or preview descriptor differs")
        models[mode] = arrays
        row = dict(mode=mode, child_exit_code=result["returncode"], visible_artifacts=public, model_step=step,
                   wall_seconds=result["wall_seconds"], rss_bytes=result["rss_bytes"],
                   confirmation_utilization_pct=[sample["utilization_pct"] for sample in samples],
                   worker_report_sha256=checkpoint["report_sha"], worker_log_sha256=checkpoint["log_sha"])
        if expected_code:
            check(stdout == mode.encode("ascii") + b"\n", "SIGKILL handshake differs")
            retry = result["same_path_retry"]
            retry_out, retry_err = logged_io(artifacts, name + "-retry", retry)
            check(retry["exit_code"] == 1 and not retry_out and b"Output path already exists" in retry_err,
                  "Same-path retry did not refuse")
            row["same_path_retry_rejected"] = True
        if mode != "before-marker":
            receipt = read(directory / "receipt.json")
            check(receipt["identity"] == IDENTITY and receipt["status"] == "PASS" and receipt["step"] == step and
                  receipt["checkpoint_sha256"] == public["model.splat"] and
                  receipt["preview_descriptor_sha256"] == public["preview.json"] and
                  receipt["preview_frame_sha256"] == result["preview_frame_sha256"], "Public receipt binding differs")
            if not expected_code:
                check(json.loads(stdout) == receipt, "Normal CLI and published receipt differ")
            receipts[mode] = receipt
            row["preview_frame_sha256"] = receipt["preview_frame_sha256"]
        if mode == "after-marker":
            positive, failure = result["validation_io"], result["wrong_hash_rejected"]
            positive_out, positive_err = logged_io(artifacts, name + "-validate", positive)
            failure_out, failure_err = logged_io(artifacts, name + "-wrong-hash", failure)
            valid = json.loads(positive_out)
            check(positive["exit_code"] == 0 and not positive_err and failure["exit_code"] == 1 and
                  not failure_out and b"SHA-256 mismatch" in failure_err and valid["status"] == "PASS" and
                  valid["identity"] == IDENTITY and valid["resume_sha256"] == public["model.splat"] and
                  valid["start_step"] == 120 and valid["training_views"] == 255 and
                  valid["target_validation"] == "all_views", "CPU restart validation or hash refusal differs")
        rows.append(row)

    check(all(len(pids) == 4 for pids in pid_sets) and not pid_sets[0] & pid_sets[1], "Fresh worker or child IDs differ")
    check(peak == report["peak_admitted_pct"], "Admission peak differs from raw timings")
    control, committed, resumed = (receipts[mode] for mode in ("control", "after-marker", "recovery"))
    check({k:v for k,v in control.items() if k != "training_seconds"} ==
          {k:v for k,v in committed.items() if k != "training_seconds"}, "Step-120 committed receipt differs")
    check(control["resume_sha256"] == before_receipt["checkpoint_sha256"] and
          control["events"] == original_receipt["events"] and control["view_indices"] == [147] and
          resumed["events"] == [] and resumed["view_indices"] == [123] and
          resumed["resume_sha256"] == committed["checkpoint_sha256"] and
          all(resumed[k] == original_receipt[k] for k in ("checkpoint_sha256", "preview_descriptor_sha256",
                                                         "preview_frame_sha256", "population", "last_loss")),
          "Population edit, sampler or recovery endpoint differs")
    check(all(rows[i]["visible_artifacts"][k] == rows[0]["visible_artifacts"][k]
              for i in (1, 2) for k in ("model.splat", "preview.json")), "SIGKILL changed model or preview bytes")
    _, original_tensors = codec.load(original / "model.splat", IDENTITY)
    for candidate, reference in ((models["before-marker"], models["control"]),
                                 (models["after-marker"], models["control"]),
                                 (models["recovery"], original_tensors)):
        check(candidate.keys() == reference.keys() and all(candidate[k].dtype == reference[k].dtype and
              candidate[k].shape == reference[k].shape and candidate[k].tobytes() == reference[k].tobytes()
              for k in candidate), "One or more checkpoint tensors differ")
    return dict(phase=348, status="VERIFIED", report_sha256=digest(report_path), phase345_report_sha256=PHASE345,
                descriptor_sha256=DESCRIPTOR, admission_ceiling_pct=15, peak_admitted_pct=peak,
                minimum_free_memory_pct=min_free, tensor_fields_exact=19, validated_training_views=valid["training_views"],
                wrong_checkpoint_hash_rejected=True, step120_event=control["events"][0],
                step121_sha256=resumed["checkpoint_sha256"], workers=rows)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--report", required=True, type=Path)
    cli.add_argument("--phase345", required=True, type=Path)
    cli.add_argument("--out", required=True, type=Path)
    args = cli.parse_args()
    evidence = audit(args.report, args.phase345)
    with args.out.open("x") as file:
        json.dump(evidence, file, indent=2, sort_keys=True)
        file.write("\n")
