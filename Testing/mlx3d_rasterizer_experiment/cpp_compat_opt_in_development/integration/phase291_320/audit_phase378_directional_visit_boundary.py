"""Read back the Phase 378 native refusal, GPU lease and frozen fixture."""
import argparse
import ast
from datetime import datetime
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
PROOF_SHA = "960ae3396ee64a7526866b556cf77bd193e8bbbe49ee66d6db065ecaf6b65719"


def check(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def git_show(tree, path):
    return subprocess.check_output(["git", "-C", str(ROOT), "--no-replace-objects", "show", f"{tree}:{path}"])


def audit(report, expected_report, tree, github):
    check(digest(report) == expected_report, "Phase 378 supervisor report hash differs")
    raw = read(report)
    events = raw["lock_events"]
    check(raw["phase"] == "378" and raw["status"] == "PASS" and raw["executed_verified"] == 1 and
          raw["reused"] == 0 and [e["event"] for e in events] == ["acquired", "owner_closed"] and
          events[0]["pid"] == events[1]["pid"], "Shared lease or supervisor evidence differs")
    saved, = raw["workers"]
    worker, stamp = saved["result"], saved["checkpoint"]
    base = report.with_name(report.stem + "_artifacts") / saved["name"]
    worker_path = base.with_suffix(".json")
    check(worker == read(worker_path) and stamp == read(base.with_suffix(".checkpoint.json")) and
          digest(worker_path) == stamp["report_sha"] and digest(base.with_suffix(".log")) == stamp["log_sha"] and
          stamp["manifest"] == raw["manifest"] and stamp["returncode"] == 0, "Worker manifest or log differs")
    gate = stamp["gate"]["confirmations"]
    first, last = [datetime.fromisoformat(reading["utc"]) for reading in gate]
    levels = [reading["utilization_pct"] for reading in gate]
    check(stamp["gate"]["ceiling"] == 15 and all(reading["status"] == "PASS" for reading in gate) and
          all(0 <= level <= 15 for level in levels) and (last-first).total_seconds() >= 2 and
          raw["peak_admitted_pct"] == max(levels), "Shared GPU readings differ")
    sources = raw["manifest"]["scripts"]
    for name, expected in sources.items():
        path = (HERE.parent / name).resolve().relative_to(ROOT)
        check(sha256(git_show(tree, path)).hexdigest() == expected, f"Frozen source differs: {name}")
    syntax = ast.parse(git_show(tree, "mlx_gs/training/directional_mean.py"))
    pullback, = [node for node in syntax.body if isinstance(node, ast.FunctionDef) and node.name == "pullback"]
    calls = {node.func.id: node.lineno for node in ast.walk(pullback) if isinstance(node, ast.Call) and
             isinstance(node.func, ast.Name)}
    check(calls["_selected_worklist"] < calls["_pullback_kernels"], "Directional kernel factory precedes worklist cap")
    proof_path = HERE / "phase378_directional_visit_cpu_readback.json"
    check(digest(proof_path) == PROOF_SHA and proof_path.read_bytes() == git_show(tree, proof_path.relative_to(ROOT)),
          "CPU proof differs from frozen tree")
    proof = read(proof_path)
    fixture, control = proof["fixture"], proof["worklist_control"]
    expected_interactions = fixture["projection"]["expected_native_list_interactions"]
    visits = fixture["projection"]["expected_directional_visits"]
    check(expected_interactions == 1415 and expected_interactions**2 == visits > 2_000_000 and
          control["admitted_replay_visits"] == 1414**2 < 2_000_000, "Separate interaction and visit limits differ")
    actual = worker["result"]
    stdout, stderr = base.with_suffix(".stdout.json"), base.with_suffix(".stderr.log")
    error = "Streamed prepared training failed: " + control["error"]
    check(actual["lease_inherited"] and actual["worker_pid"] != actual["cli_pid"] and
          actual["returncode"] == 1 and actual["module"] == "mlx_gs.prepared_train_streamed" and
          actual["error"] == error and not actual["output_created"] and actual["unchanged_fixture"] and
          raw["matrix"] == dict(**actual, fresh_cli_children=1, training_source_photo_reads=0) and
          not os.path.lexists(base.with_suffix(".private")) and stdout.read_bytes() == b"" and
          stderr.read_text().strip() == error and all(
              digest(path) == actual[key] == worker["output_checksums"][key]
              for path, key in ((stdout, "stdout_sha256"), (stderr, "stderr_sha256"))),
          "Literal refusal, exact stderr or absent output evidence differs")
    check(all(digest(base.with_suffix(".fixture") / name) == expected for name, expected in fixture["files"].items()),
          "Native fixture bytes differ")
    return dict(phase=378, status="VERIFIED", github_commit=github, source_tree=tree,
                supervisor_report_sha256=expected_report, verified_source_files=len(sources),
                gpu_admission_readings=levels, expected_list_interactions=expected_interactions,
                directional_replay_visits=visits, positive_cpu_replay_visits=control["admitted_replay_visits"],
                before_directional_kernel_factory=True, fresh_cli_children=1, cli_returncode=actual["returncode"],
                cli_error=error, stdout_sha256=actual["stdout_sha256"], stderr_sha256=actual["stderr_sha256"],
                cli_rss_bytes=actual["rss_bytes"], cli_seconds=actual["wall_seconds"],
                output_created=False, unchanged_fixture=True, training_source_photo_reads=0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("report", "out"):
        parser.add_argument("--" + field, type=Path, required=True)
    for field in ("expected-report-sha", "source-tree", "github-commit"):
        parser.add_argument("--" + field, required=True)
    args = parser.parse_args()
    outcome = audit(args.report, args.expected_report_sha, args.source_tree, args.github_commit)
    with args.out.open("x") as handle:
        json.dump(outcome, handle, indent=2, sort_keys=True)
        handle.write("\n")
