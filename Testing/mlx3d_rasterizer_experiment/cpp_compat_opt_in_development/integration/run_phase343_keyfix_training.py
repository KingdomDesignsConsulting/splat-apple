"""Guarded M4 corrected-key training core and step-120 recovery contract."""
import json
from pathlib import Path
import sys
from time import sleep
from unittest.mock import patch

import numpy as np

import phase191_training_lease as training_lease
import run_phase181_matched_capacity as admission
from phase138_checkpoint import hash_inventory
from phase140_gpu_lease import require_inherited_lease
from phase147_evidence import indexed
from qualification_common import ROOT, digest, invariants, inventory, metadata, write_report
from run_phase164_dense import parser
from run_phase231_foundation import campaign
from run_phase261_integrated import SOURCES
from run_phase297_replay import check, resource
from run_phase334_kitchen_final import DOC, GPU_CEILING, shared_admission


STAGE = "343"
CONTRACT = "phase291_320/PHASE343_KEYFIX_TRAINING_CONTRACT.md"
EXTRA_SOURCES = (
    CONTRACT, "phase291_320/phase343_keyfix_contract.py", "run_phase181_matched_capacity.py",
    "run_phase297_replay.py", "run_phase334_kitchen_final.py", "phase291_320/wheels.json",
    "../../../../mlx_gs/training/keyfix_identity.py", "../../../../mlx_gs/training/deterministic_shape_keyfix.py",
    "../../../../mlx_gs/training/deterministic_shape.py", "../../../../mlx_gs/training/bounded_tiles_keyfix.py",
    "../../../../mlx_gs/training/gradient_reference.py",
)


def jobs(stage):
    check(stage==STAGE and GPU_CEILING==15,"Unexpected Phase 343 stage or resource policy")
    return [dict(stage=stage,kind="contracts",workload="depth-key-training",density="2x32x16",block=0,
                 mode="world-vjp-and-edit",seed=34301,gpu_ceiling=GPU_CEILING)]


def physical(args):
    require_inherited_lease()
    job=json.loads(args.worker)
    check(job in jobs(STAGE),"Unexpected training qualification job")
    wheels=json.loads((args.out.parent/"wheel_cache_manifest.json").read_text())
    check(wheels==json.loads((DOC/"wheels.json").read_text()) and not wheels["missing"],"Wheel inventory differs")
    import mlx.core as mx
    from phase291_320.phase343_keyfix_contract import differential_contract, edit_contract
    mx.set_cache_limit(6*2**30)
    try:
        admission_sample=resource(mx)
        numerical=differential_contract(args.out.with_suffix(".vjp"))
        boundary=edit_contract(args.out.with_suffix(".private"))
        result=dict(passed=numerical["passed"] and boundary["passed"],numerical=numerical,boundary=boundary,
                    dataset_reads=0,resources=[admission_sample,resource(mx)])
    finally:
        sleep(4)
    write_report(args.out,dict(status="PASS",job=job,invariants=invariants(),runtime=metadata(),
                  dependency_inventory_sha=hash_inventory(inventory()),result=result,
                  output_checksums=dict(step119=boundary["step119_sha256"],
                      live121=boundary["rows"][-1]["checkpoint_sha256"][0],
                      restored121=boundary["rows"][-1]["checkpoint_sha256"][1])))
    return 0


def summarize(rows,stage):
    row,=indexed(rows,jobs(stage)).values()
    return dict(numerically_qualified=row["result"]["passed"])


def main():
    sys.path.insert(0,str(ROOT))
    cli=parser()
    cli.add_argument("--cpu-preflight",action="store_true")
    args=cli.parse_args()
    if args.worker:
        return physical(args)
    if args.cpu_preflight:
        from phase291_320.phase343_keyfix_contract import oracle_case
        cases={}
        for case in ("ordinary","even-spill","odd-wrap"):
            rgb,gradients,signed=oracle_case(case)
            cases[case]=dict(frame_max=float(np.max(rgb)),gradient_max_abs=[float(np.max(abs(g))) for g in gradients],
                             cotangent_range=[float(signed.min()),float(signed.max())])
        write_report(args.out,dict(status="PASS",stage=STAGE,job=jobs(STAGE)[0],cases=cases,dataset_reads=0))
        return 0
    check(args.resume_from is None and args.stop_after is None,"Fresh complete matrix required")
    with (patch.object(admission,"CEILING",GPU_CEILING),patch.object(training_lease,"stable_gate",shared_admission)):
        return campaign(args,STAGE,Path(__file__).name,jobs,summarize,(*SOURCES,*EXTRA_SOURCES))


if __name__=="__main__":
    sys.exit(main())
