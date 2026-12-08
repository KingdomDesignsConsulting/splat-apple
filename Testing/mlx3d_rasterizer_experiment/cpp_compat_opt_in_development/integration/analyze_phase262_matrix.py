"""Compute matched objective and population contrasts from published audit data."""
import argparse
import json
from pathlib import Path


def contrasts(matrix):
    results = {}
    for row in matrix:
        j = row["job"]
        cells = results.setdefault((j["workload"],j["block"]),{})
        if j["mode"] in cells:
            raise ValueError("Repeated comparison cell")
        cells[j["mode"]] = row
    contrast = []
    for (scene,block), cells in sorted(results.items()):
        expected = {"fixed-frozen","fixed-cache","dynamic-frozen","dynamic-cache"}
        if set(cells) != expected:
            raise ValueError("Incomplete four-cell block")
        ff, fc, df, dc = (cells[key] for key in ("fixed-frozen","fixed-cache","dynamic-frozen","dynamic-cache"))
        def delta(a,b,metric):
            return b["final"]["held"][metric]-a["final"]["held"][metric]
        def ratio(a,b):
            return 100*(b["elapsed_ms"]/a["elapsed_ms"]-1)
        def pops(row):
            return [(e["step"],e["cloned"],e["split"],e["pruned"],e["after"]) for e in row["events"]]
        reference_threshold = {"fern":21.571,"bonsai":12.938}[scene]
        def computed_time(row):
            return next((x["observed_ms"] for x in row["curve"]
                         if x["quality"]["held"]["psnr"]>=reference_threshold),None)
        contrast.append(dict(scene=scene,block=block,seed=ff["job"]["seed"],
            fixed_cache_elapsed_delta_pct=ratio(ff,fc), dynamic_cache_elapsed_delta_pct=ratio(df,dc),
            cache_interaction_ms=(dc["elapsed_ms"]-df["elapsed_ms"])-(fc["elapsed_ms"]-ff["elapsed_ms"]),
            fixed_cache_delta_psnr=delta(ff,fc,"psnr"), dynamic_cache_delta_psnr=delta(df,dc,"psnr"),
            fixed_cache_delta_ssim=delta(ff,fc,"ssim"),dynamic_cache_delta_ssim=delta(df,dc,"ssim"),
            frozen_dynamic_delta_psnr=delta(ff,df,"psnr"), frozen_dynamic_delta_ssim=delta(ff,df,"ssim"),
            cache_trajectory_counts_equal=pops(df)==pops(dc),
            dynamic_allocator_peak_delta_bytes=dc["peak"]-df["peak"],
            threshold_psnr=reference_threshold,
            observed_threshold_ms={key:computed_time(row) for key,row in cells.items()}))
    return contrast


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audit",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    report=json.loads(args.audit.read_text())
    results=contrasts(report["matrix"])
    with args.output.open("x") as out:
        json.dump(results,out,indent=2)
        out.write("\n")
    for item in results:
        print(item["scene"],item["block"],"fixed%",round(item["fixed_cache_elapsed_delta_pct"],2),
              "dynamic%",round(item["dynamic_cache_elapsed_delta_pct"],2),
              "dynamic dB",round(item["dynamic_cache_delta_psnr"],4),
              "SSIM",round(item["dynamic_cache_delta_ssim"],6),
              "same edit counts",item["cache_trajectory_counts_equal"])


if __name__=="__main__":
    main()
