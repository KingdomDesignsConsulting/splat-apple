"""Retain named GPU worker exclusions without classifying a test directory as GPU work."""

import os
from pathlib import Path
import re
import shlex
from unittest.mock import patch

import phase140_gpu_lease as lease
import run_phase407_subgroup_profile as profile
from qualification_common import command

LEGACY = re.compile(r"(?:train_mlx\.py|train_torch\.py|benchmark_mlx_vs_torch\.py|" + lease.LEGACY.pattern + ")$")
TRIANGLE = frozenset({
    "benchmark.py", "train_run.py", "evaluate.py", "monitor.py", "pipeline.py",
    "heldout_benchmark.py", "check_simd_candidate.py", "compare_timing.py", "run_runtime.py",
})


def campaign_legacy_pids(table, current):
    """Keep Phase 140/191 exclusions and recognize the script executed by Triangle Python."""
    with patch.object(lease, "LEGACY", LEGACY):
        found = set(profile.original_legacy_pids(table, current))
    for line in table.splitlines():
        fields = line.split(maxsplit=2)
        if len(fields) != 3 or not fields[0].isdigit() or int(fields[0]) == current:
            continue
        try:
            args = shlex.split(fields[2])
        except ValueError:
            args = fields[2].split()
        if not args or not ("python" in Path(args[0]).name.lower() or Path(args[0]).name == "conda"):
            continue
        # ps may omit quotes around a path with spaces. Only the first script is
        # executing. Testing/run.py may pass a future benchmark as an argument.
        script = next((Path(arg).name for arg in args[1:] if arg.endswith(".py")), None)
        if script == "profile_tilelist.py" or (
                "/envs/triangle_splatting/bin/python" in args[0] and script in TRIANGLE):
            found.add(int(fields[0]))
    return sorted(found)


def host_guard():
    rc, table, _ = command(["ps", "-axo", "pid=,ppid=,command="], timeout=10)
    if rc or not table.strip():
        raise lease.AdmissionBusy("Process inventory unavailable")
    running = campaign_legacy_pids(table, os.getpid())
    if running:
        raise lease.AdmissionBusy(f"Concurrent project workers: {running}")
    return dict(profile.resource_guard(), legacy_workers=[])


def admission(report, **options):
    gate = profile.prior.shared_admission(report, **options)
    gate["host"] = host_guard()
    return gate
