"""Validate and screen a narrower rank temporary for ordinary 256-lane radix passes."""
import argparse
from contextlib import nullcontext
import hashlib
import json
from pathlib import Path
import platform
from statistics import median
import sys
import time
from unittest.mock import patch

from phase138_checkpoint import hash_inventory
from phase140_gpu_lease import require_inherited_lease
from phase147_evidence import indexed
from qualification_common import ROOT, digest, invariants, inventory, metadata, write_report
from run_phase140_143 import parent
from run_phase156_157_isolated import FROZEN, make_scene, snapshot


def jobs(_):
    return [dict(kind="rank_width",workload=workload,density="moderate",block=block,
                 seed=8210+block,mode="paired")
            for block in range(2) for workload in ("small","fullhd","highres")]


def summarize(rows, phase):
    return [dict(job=row["job"], cases=row["sort_cases"], timing=row["timing"],
                 rank_logical_bytes_saved=row["rank_logical_bytes_saved"])
            for row in indexed(rows,jobs(phase)).values()]


def rank8_scope(mx, module, counts):
    original = module._radix_rank_hist_kernel
    def rank8(*, output_dtypes, threadgroup, **options):
        if tuple(threadgroup) != (256,1,1) or list(output_dtypes) != [mx.int32,mx.int32]:
            raise ValueError("Unexpected rank kernel contract")
        counts.append(options["output_shapes"][0][0])
        return original(output_dtypes=[mx.uint8,mx.int32],threadgroup=threadgroup,**options)
    return patch.object(module,"_radix_rank_hist_kernel",rank8)


def verify(mx,np,module,seed):
    rng=np.random.default_rng(seed)
    checks={}
    for tiles in (255,256,4095,4096,8160,8193):
        for size in (0,1,31,32,255,256,257,511,512,513,4097):
            for style in ("mixed","ones","sentinels"):
                keys=rng.integers(0,tiles,size,dtype=np.uint32)
                if style == "mixed":
                    keys[::7] = np.iinfo(np.uint32).max
                elif style == "sentinels":
                    keys.fill(np.iinfo(np.uint32).max)
                else:
                    keys.fill(tiles-1)
                want=np.argsort(keys,kind="stable").astype(np.int32)
                with rank8_scope(mx,module,[]):
                    candidate=module._selective_final3_argsort(mx.array(keys),tiles,scatter_group=512)
                    mx.eval(candidate)
                observed=np.asarray(candidate)
                if not np.array_equal(observed,want):
                    raise ValueError(f"Stable permutation mismatch {tiles}/{size}/{style}")
                checks[f"{tiles}/{size}/{style}"]=hashlib.sha256(observed.tobytes()).hexdigest()
    return checks


def worker(args):
    require_inherited_lease()
    sys.path.insert(0,str(ROOT))
    import mlx.core as mx
    import numpy as np
    from mlx_gs.core.gaussians import Gaussians
    from mlx_gs.renderer import mlx3d_cpp_compat as api
    from mlx_gs.renderer.experimental_m4 import ExperimentalM4Renderer
    from bench_phase49_breakdown import camera,scene

    job=json.loads(args.worker)
    dims={"small":(640,360),"fullhd":(1920,1080),"highres":(2560,1440)}
    w,h=dims[job["workload"]]
    mx.set_cache_limit(6*2**30)
    module=sys.modules[api._renderer_class().__module__]
    data=(scene(4096) if job["workload"]=="small"
          else make_scene(mx,np,Gaussians,job["seed"],"moderate"))
    engines={mode:ExperimentalM4Renderer(data,supported_device=True) for mode in ("rank32","rank8")}
    checksums={}
    timing=[]
    max_touched=0
    for i in range(9):
        results={}
        row={}
        modes=("rank32","rank8") if (i+job["block"])%2==0 else ("rank8","rank32")
        for mode in modes:
            seen=[]
            ctx=rank8_scope(mx,module,seen) if mode=="rank8" else nullcontext()
            cam=camera(w,h,3+i//3)
            with ctx:
                start=time.perf_counter()
                output=engines[mode].render(cam)
                mx.eval(output)
                elapsed=(time.perf_counter()-start)*1000
            arr=np.asarray(output)
            if arr.shape != (h,w,3) or arr.dtype != np.float32 or not np.isfinite(arr).all():
                raise ValueError("Unexpected RGB")
            results[mode]=hashlib.sha256(arr.tobytes()).hexdigest()
            row[mode]=dict(ms=elapsed, memory=snapshot(mx),
                           counts=dict(engines[mode]._renderer.last_frame_counts))
            if mode=="rank8":
                if (job["workload"]!="small") != bool(seen):
                    raise ValueError(f"Rank candidate produced unexpected dispatch: {seen}")
                max_touched=max(max_touched,sum(seen))
        if results["rank32"]!=results["rank8"] or row["rank32"]["counts"]!=row["rank8"]["counts"]:
            raise ValueError("Renderer RGB or capacity differed")
        checksums[f"frame_{i}"]=results["rank32"]
        timing.append(row)
    cases=verify(mx,np,module,job["seed"]) if job["workload"]=="small" else {}
    checksums.update(cases)
    warm=[r["rank8"]["ms"]-r["rank32"]["ms"] for r in timing[1:]]
    write_report(args.out,dict(status="PASS",job=job,invariants=invariants(),
        dependency_inventory_sha=hash_inventory(inventory()),runtime=metadata(),
        output_checksums=checksums,sort_cases=len(cases),
        timing=dict(warm_delta=median(warm),warm_range=[min(warm),max(warm)],samples=timing),
        rank_logical_bytes_saved=max_touched*6,
        accounting="Three fewer bytes written and read for each stored ordinary-pass rank"))
    return 0


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--attest-m4",action="store_true")
    p.add_argument("--worker")
    p.add_argument("--reference",type=Path)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--resume-from",type=Path)
    p.add_argument("--stop-after",type=int)
    a=p.parse_args()
    if a.worker:
        return worker(a)
    if not a.attest_m4 or platform.system()!="Darwin" or platform.machine()!="arm64":
        p.error("M4 attestation required")
    for path,sha in FROZEN.items():
        if digest(ROOT/path)!=sha:
            p.error(f"Frozen source differs: {path}")
    a.phase="158"
    return parent(a,worker_script=Path(__file__).name,job_factory=jobs,summary_factory=summarize,
        extra_sources=("phase147_evidence.py","run_phase156_157_isolated.py",
                       "run_phase154_policy_comparison.py","../../../../mlx_gs/renderer/experimental_m4.py"))


if __name__=="__main__":
    sys.exit(main())
