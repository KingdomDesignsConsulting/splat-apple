"""Leased Phase 299 row-only diagnostic using the two Phase 297 frozen captures."""
import json
from pathlib import Path
import sys
from time import sleep

from phase138_checkpoint import hash_inventory
from phase140_gpu_lease import require_inherited_lease
from phase147_evidence import indexed
from qualification_common import HERE, ROOT, digest, invariants, inventory, metadata, write_report
from run_phase164_dense import parser
from run_phase231_foundation import campaign
from run_phase261_integrated import SOURCES
from run_phase295_control import PROTOCOL, PIN, verify_sources
from run_phase297_replay import CASES, CONTROL, EVIDENCE, check, resource

CAPTURES = EVIDENCE / "phase291-320/phase297-replay-20261209-001647_artifacts"
REFERENCE = CONTROL / "phase298_original_shape_audit.json"
INPUTS = {
    "296": ("real_bonsai_4096x256x192_0_296.private.npz","aced502b6f91c9a39394785d11e274e4ea088a653f84676197a93d19125ef0a0"),
    "287": ("real_bonsai_4096x256x192_1_287.private.npz","b1f177a975bf91a52762a16c34ba36b4835088614d2b384bd6899fa2abe1e67c"),
}


def jobs(stage):
    verify_sources()
    check(stage == "299" and digest(PROTOCOL) == PIN, "Unexpected stage or protocol")
    original = {r["case"]: r for r in json.loads(REFERENCE.read_text())["originals"]}
    rows = []
    for block,(case,(name, capture_sha)) in enumerate(INPUTS.items()):
        base, checkpoint_sha, _, row, stable_id, _, _, _ = CASES[case]
        check(original[case]["checkpoint_sha256"] == checkpoint_sha and original[case]["capture_sha256"] == capture_sha
              and original[case]["row"] == row and original[case]["stable_id"] == stable_id,
              "Original checkpoint or reference identity changed")
        rows.append(dict(stage=stage,kind="real",workload="bonsai",density="4096x256x192",
                         block=block,mode=case,seed=20404 if case=="296" else 20403,
                         gpu_ceiling=35,capture_sha256=capture_sha,checkpoint_sha256=checkpoint_sha))
    return rows


def worker(args):
    require_inherited_lease()
    job=json.loads(args.worker)
    check(job in jobs("299"), "Unexpected shape probe")
    check(json.loads((args.out.parent/"wheel_cache_manifest.json").read_text())
          == json.loads((CONTROL/"wheels.json").read_text()), "Wheel inventory differs")
    case=job["mode"]
    base,checkpoint_sha,identity,row,*_ = CASES[case]
    capture=CAPTURES / INPUTS[case][0]
    checkpoint=(EVIDENCE/base).with_suffix(".private.splat")
    check(digest(capture)==job["capture_sha256"] and digest(checkpoint)==checkpoint_sha,
          "Original private inputs differ")
    sys.path.insert(0,str(ROOT))
    import mlx.core as mx
    import numpy as np
    from phase291_320.phase299_pixel_shape_metal import run_case
    mx.set_cache_limit(6*2**30)
    try:
        before=resource(mx)
        result=run_case(mx,np,case,capture,checkpoint,identity,row,out=args.out.with_suffix(".private.npz"))
        after=resource(mx)
    finally:
        sleep(4)
    check(type(result.get("contract_pass")) is bool,"Missing numerical outcome")
    write_report(args.out,dict(status="PASS",job=job,invariants=invariants(),runtime=metadata(),
                               dependency_inventory_sha=hash_inventory(inventory()),result=result,
                               resource_samples=[before,after],output_checksums=dict(
                               capture=job["capture_sha256"],checkpoint=checkpoint_sha,
                               native_pixels=result["native_pixel_sha256"])))
    return 0


def summarize(rows,stage):
    return [dict(case=r["job"]["mode"], contract_pass=r["result"]["contract_pass"])
            for r in indexed(rows,jobs(stage)).values()]


if __name__=="__main__":
    args=parser().parse_args()
    args.out.parent.mkdir(parents=True,exist_ok=True)
    sys.exit(worker(args) if args.worker else campaign(args,"299",Path(__file__).name,jobs,summarize,
        (*SOURCES,"run_phase297_replay.py","run_phase295_control.py","run_phase164_dense.py","run_phase181_matched_capacity.py",
         "phase291_320/phase299_pixel_shape_metal.py","phase291_320/phase298_pixel_shape_vjp.py",
         "phase291_320/phase298_original_shape_audit.json","phase291_320/bonsai_protocol.json",
         "phase291_320/control_pins.json","phase291_320/wheels.json")))
