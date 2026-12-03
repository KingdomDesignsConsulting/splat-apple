"""Qualify stable compaction and measure downstream attribute movement."""
import json
from pathlib import Path
from statistics import median
import sys
from time import perf_counter
from unittest.mock import patch

from phase138_checkpoint import hash_inventory
from phase140_gpu_lease import require_inherited_lease
from phase188_visibility_compaction import compact, scatter_kernel
from qualification_common import ROOT, command, invariants, inventory, metadata, write_report
from run_phase164_dense import launch, memory, parser
from run_phase181_matched_capacity import CEILING, stable_gate, verify
from run_phase183_preflight_lifecycle import DEPENDENCIES
from run_phase187_188_gpu_geometry import compaction, jobs, summarize as summarize_masks
import run_phase140_143 as harness


def attribute_costs(mx,np,job):
    rng = np.random.default_rng(job["seed"])
    count = 500_000
    shapes = ((count,3),(count,3),(count,4),(count,1),(count,1,3))
    attributes = [mx.array(rng.random(shape,dtype=np.float32)) for shape in shapes]
    kernel = scatter_kernel(mx)
    rows = []
    for fraction in (.25,.75):
        visible = rng.random(count)<fraction
        mask = mx.array(visible)
        mx.eval(mask,*attributes)
        index_ms, gather_ms, combined_ms, reuse_ms = [], [], [], []
        for _ in range(8):
            start = perf_counter()
            ids,kept = compact(mx,kernel,mask)
            mx.eval(ids)
            indexed = perf_counter()
            gathered = [array[ids] for array in attributes]
            mx.eval(*gathered)
            finished = perf_counter()
            index_ms.append((indexed-start)*1000)
            gather_ms.append((finished-indexed)*1000)
            combined_ms.append((finished-start)*1000)
            # Only the identical mask and identical source arrays can reuse
            # this evaluated workspace directly.
            tick = perf_counter()
            mx.eval(*gathered)
            reuse_ms.append((perf_counter()-tick)*1000)
        originals = np.flatnonzero(visible)
        for source,subset in zip(attributes,gathered):
            if not np.array_equal(np.asarray(source)[originals], np.asarray(subset)):
                raise ValueError("Compacted attributes differ from original-index reference")
        rows.append(dict(fraction=fraction,size=count,kept=kept,index_bytes=ids.nbytes,
            attribute_bytes=sum(array.nbytes for array in gathered),
            index_median_ms=median(index_ms[1:]),gather_median_ms=median(gather_ms[1:]),
            combined_median_ms=median(combined_ms[1:]),same_mask_reuse_median_ms=median(reuse_ms[1:]),
            raw=list(zip(index_ms,gather_ms,combined_ms,reuse_ms)),allocator=memory(mx)))
    return rows


def worker(args):
    require_inherited_lease()
    sys.path.insert(0,str(ROOT))
    import mlx.core as mx
    import numpy as np

    job = json.loads(args.worker)
    if job not in jobs("188") or hash_inventory(inventory())!=DEPENDENCIES:
        raise ValueError("Unexpected compaction fixture or dependencies")
    mx.set_cache_limit(6*2**30)
    results,checksums = compaction(mx,np,job)
    results["attribute_movement"] = attribute_costs(mx,np,job)
    write_report(args.out,dict(status="PASS", job=job, invariants=invariants(), runtime=metadata(),
        dependency_inventory_sha=DEPENDENCIES, gpu_ceiling=CEILING,
        output_checksums=checksums, results=results, thermal=command(["pmset","-g","therm"])[1].strip()))
    return 0


def summarize(rows,phase):
    results = summarize_masks(rows,phase)
    for result in results:
        evidence = result["results"]["attribute_movement"]
        if [r["fraction"] for r in evidence] != [.25,.75] or any(
            r["size"]!=500_000 or r["index_bytes"]!=4*r["kept"] or
            r["attribute_bytes"]!=56*r["kept"] for r in evidence
        ):
            raise ValueError("Compacted attribute layout or fixture differs")
    return results


if __name__=="__main__":
    args=parser().parse_args()
    if args.worker:
        sys.exit(worker(args))
    with patch.object(harness,"stable_gpu_gate",stable_gate),patch.object(harness,"verify",verify):
        sys.exit(launch(args,"188",Path(__file__).name,jobs,summarize,(
            "phase166_scene_inputs.py","phase187_spatial_clusters.py","phase188_visibility_compaction.py",
            "run_phase181_matched_capacity.py","run_phase183_preflight_lifecycle.py",
            "run_phase187_188_gpu_geometry.py","run_phase164_dense.py",
        )))
