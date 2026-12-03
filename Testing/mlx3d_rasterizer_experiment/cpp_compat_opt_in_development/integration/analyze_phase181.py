"""Audit the exact dense-QHD factorial checkpoints and report paired effects."""
import argparse
from pathlib import Path
from statistics import median

from qualification_common import HERE,digest,invariants,write_report
from run_phase140_143 import label
from run_phase181_matched_capacity import CELLS,MODES,jobs,read,summarize,verify


def cell_effect(left,right):
    times=lambda row:[f["wall_ms"] for f in row["frames"]]
    a,b=times(left),times(right)
    return {"first_ms":a[0]-b[0],"warm_ms":median(x-y for x,y in zip(a[1:],b[1:]))}


def contrasts(rows):
    per_block=[]
    for block in range(4):
        lookup={(r["job"]["mode"],r["job"]["density"]):r for r in rows if r["job"]["block"]==block}
        effects={}
        absolute={}
        for baseline in MODES:
            records={cell:lookup[baseline,cell] for cell in CELLS}
            for category, left, right in [
                ("retry_with_cache","retry_keep","fit_keep"),
                ("retry_without_cache","retry_clear","fit_clear"),
                ("clear_without_retry","fit_clear","fit_keep"),
                ("clear_with_retry","retry_clear","retry_keep"),
            ]:
                effects[f"{baseline}/{category}"]=cell_effect(records[left],records[right])
            retry_keep=effects[f"{baseline}/retry_with_cache"]
            retry_clear=effects[f"{baseline}/retry_without_cache"]
            effects[f"{baseline}/interaction"]={name:retry_clear[name]-retry_keep[name] for name in retry_keep}
            for cell,row in records.items():
                absolute[f"{baseline}/{cell}"]=dict(
                    first_ms=row["frames"][0]["wall_ms"],
                    warm_ms=median(f["wall_ms"] for f in row["frames"][1:]),
                    predecessor_warm_ms=median(f["wall_ms"] for f in row["history"][1:]),
                    clear_ms=row["intervention_ms"],
                    cache_before=row["before_intervention"]["cache"],
                    cache_after=row["after_intervention"]["cache"],
                    active_before=row["before_intervention"]["active"],
                    active_after=row["after_intervention"]["active"],
                    cache_after_dense=row["frames"][-1]["memory"]["cache"],
                    peak=max(f["memory"]["peak"] for f in row["frames"]),
                    rss=max(f["memory"]["rss"] for f in row["frames"]))
        for cell in CELLS:
            effects[f"phase155_vs_release/{cell}"]=cell_effect(lookup["phase155",cell],lookup["release",cell])
        per_block.append(dict(block=block,effects=effects,absolute=absolute))
    return per_block


def aggregate(blocks,category):
    def metrics(values):
        m=median(values)
        return dict(median=m,minimum=min(values),maximum=max(values),
                    positive=sum(v>0 for v in values),negative=sum(v<0 for v in values))
    return {key:{column:metrics([b[category][key][column] for b in blocks]) for column in data}
            for key,data in blocks[0][category].items()}


def audit(report):
    data=read(report)
    directory=report.with_name(report.stem+"_artifacts")
    manifest=read(directory/"manifest.json")
    if (data["phase"]!="181" or data["status"]!="PASS" or manifest!=data["manifest"]
            or manifest["invariants"]!=invariants() or manifest["jobs"]!=jobs("181")):
        raise ValueError("Phase 181 input or completeness mismatch")
    for path,identity in manifest["scripts"].items():
        if digest(HERE/path)!=identity:
            raise ValueError(f"Source digest mismatch: {path}")
    verified=[]
    for job in jobs("181"):
        name=label(job)
        match=verify(directory,name,job,manifest)
        if match is None:
            raise ValueError(f"Missing checkpoint {name}")
        checkpoint,result=match
        if (result["dependency_inventory_sha"]!=data["runtime_dependency_sha256"]
                or result["invariants"]!=manifest["invariants"]):
            raise ValueError(f"Worker dependency/source identity differs: {name}")
        verified.append(dict(checkpoint=checkpoint,result=result))
    if summarize(verified,"181")!=data["matrix"]:
        raise ValueError("The raw files and recorded matrix disagree")
    compared=contrasts([v["result"] for v in verified])
    return dict(status="PASS",blocks=compared,effects=aggregate(compared,"effects"),
                absolute=aggregate(compared,"absolute"),report_sha=digest(report),
                workers=len(verified),rgb_pairs=4*7*6,reused=data["reused"],
                peak_admitted=max(s["utilization_pct"] for r in verified for s in r["checkpoint"]["gate"]["confirmations"]),
                minimum_free=min(r["checkpoint"]["free_memory_pct"] for r in verified))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--report",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    result=audit(a.report)
    write_report(a.out,result)
    print("PHASE181 AUDIT PASS",result["workers"],result["rgb_pairs"])
