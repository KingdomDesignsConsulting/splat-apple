"""Locked Phase 148/150 contract and interaction matrix using Phase 146 fixtures."""
import argparse
from pathlib import Path
import platform
import sys
from unittest.mock import patch

import run_phase146_reserve_guard as regression
from qualification_common import ROOT
from phase140_gpu_lease import require_inherited_lease
from phase147_evidence import indexed, parity
from run_phase140_143 import parent

def summarize(rows, phase):
    matrix = indexed(rows, regression.jobs(phase))
    for block in range(4):
        lookup = lambda mode: next(r for key,r in matrix.items()
                                  if key[0]=="lifecycle" and key[3]==block and key[4]==mode)
        tags = ["initial"] + [f"{prefix}_{i}" for i in range(6) for prefix in
                              ("small_first","small_warm","fullhd_restore","highres_return","highres_warm")]
        parity(lookup("keep")["output_checksums"],lookup("guard")["output_checksums"],tags)
    return regression.summarize(rows,phase)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--worker")
    p.add_argument("--reference",type=Path)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--resume-from",type=Path)
    p.add_argument("--stop-after",type=int)
    p.add_argument("--attest-m4",action="store_true")
    a=p.parse_args()
    if a.worker:
        require_inherited_lease()
        sys.path.insert(0,str(ROOT))
        from mlx_gs.renderer.experimental_m4 import ExperimentalM4Renderer
        import phase146_reserve_guard as original
        with patch.object(original,"ExperimentalReserveResetRenderer",ExperimentalM4Renderer):
            return regression.worker(a)
    if not a.attest_m4 or platform.system()!="Darwin" or platform.machine()!="arm64":
        p.error("M4 attestation required")
    a.phase="150"
    return parent(a,worker_script=Path(__file__).name,job_factory=regression.jobs,summary_factory=summarize,
        extra_sources=("phase147_evidence.py","run_phase146_reserve_guard.py","phase146_reserve_guard.py",
                       "phase142_combined.py","../../../../mlx_gs/renderer/experimental_m4.py"))

if __name__=="__main__":
    sys.exit(main())
