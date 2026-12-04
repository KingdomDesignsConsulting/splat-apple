"""Training admission layered on the archived GPU isolation and checkpoint stack."""
import re
from unittest.mock import patch

import phase140_gpu_lease as lease
import run_phase140_143 as harness
from run_phase164_dense import launch
from run_phase181_matched_capacity import stable_gate, verify


def run_campaign(args,phase,script,jobs,summarize,sources):
    names=re.compile(r"(?:train_mlx\.py|train_torch\.py|benchmark_mlx_vs_torch\.py|"
                     +lease.LEGACY.pattern+")$")
    with patch.object(lease,"LEGACY",names),patch.object(harness,"stable_gpu_gate",stable_gate),patch.object(harness,"verify",verify):
        return launch(args,phase,script,jobs,summarize,sources)
