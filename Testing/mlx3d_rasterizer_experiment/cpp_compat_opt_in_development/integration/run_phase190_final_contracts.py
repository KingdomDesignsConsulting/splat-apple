"""Fresh original API contract checks against the frozen recommended fallback."""
import json
from pathlib import Path
import sys
from unittest.mock import patch

from phase138_checkpoint import hash_inventory
from phase140_gpu_lease import require_inherited_lease
from phase147_evidence import indexed
from qualification_common import ROOT, command, digest, invariants, inventory, metadata, write_report
from run_phase164_dense import launch, parser
from run_phase181_matched_capacity import CEILING, stable_gate, verify
from run_phase183_preflight_lifecycle import DEPENDENCIES
import run_phase140_143 as harness


def jobs(_):
    return [dict(kind="contracts",workload="api",density="contract",block=0,mode=mode,
                 seed=0,gpu_ceiling=CEILING) for mode in ("adapter","phase155")]


def worker(args):
    require_inherited_lease()
    sys.path.insert(0,str(ROOT))
    import mlx.core as mx
    from mlx_gs.renderer import mlx3d_cpp_compat as adapter
    from mlx_gs.renderer.experimental_m4 import ExperimentalM4Renderer
    from run_phase124_api_contract import worker as run_contracts

    job=json.loads(args.worker)
    if job not in jobs("190") or hash_inventory(inventory())!=DEPENDENCIES:
        raise ValueError("Unexpected contract job or pinned dependencies")
    mx.set_cache_limit(6*2**30)
    reference=args.out.with_name(args.out.stem+"_reference.py")
    code,source,_=command(["git","show","6487258:mlx_gs/renderer/mlx3d_cpp_compat.py"])
    if code:
        raise ValueError("Frozen contract reference unavailable")
    with reference.open("x") as handle:
        handle.write(source)
    detail=args.out.with_name(args.out.stem+"_detail.json")

    def persistent(data,**options):
        return ExperimentalM4Renderer(data,supported_device=True,**options)

    def one_shot(data,camera,background=None,**options):
        view,bg=adapter._camera(camera),adapter._background(background)
        return persistent(data,**options)._render_prepared(view,bg)

    if job["mode"]=="phase155":
        with patch.object(adapter,"PersistentCppCompatRenderer",persistent), patch.object(
            adapter,"render_cpp_compat",one_shot
        ):
            passed=run_contracts(detail,reference)
    else:
        passed=run_contracts(detail,reference)
    observed=json.loads(detail.read_text())
    if not passed or observed["count"]!=65:
        raise ValueError(f"Final contract checks failed for {job['mode']}")
    write_report(args.out,dict(status="PASS",job=job,invariants=invariants(),runtime=metadata(),
        dependency_inventory_sha=DEPENDENCIES,gpu_ceiling=CEILING,contracts=observed,
        output_checksums={"contract_detail":digest(detail)}))
    return 0


def summarize(rows,phase):
    verified=indexed(rows,jobs(phase))
    return [
        dict(mode=row["job"]["mode"],contracts=row["contracts"]["count"],
             status=row["contracts"]["status"],detail_sha=row["output_checksums"]["contract_detail"])
        for row in verified.values()
    ]


if __name__=="__main__":
    args=parser().parse_args()
    if args.worker:
        sys.exit(worker(args))
    with patch.object(harness,"stable_gpu_gate",stable_gate),patch.object(harness,"verify",verify):
        sys.exit(launch(args,"190",Path(__file__).name,jobs,summarize,(
            "run_phase164_dense.py","run_phase181_matched_capacity.py","run_phase183_preflight_lifecycle.py",
        )))
