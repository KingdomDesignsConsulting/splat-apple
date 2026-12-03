"""Rebuild the Phase 182 summary from source-bound, GPU-gated checkpoints."""
import argparse
from pathlib import Path
from statistics import median

from qualification_common import HERE,digest,invariants,write_report
from run_phase140_143 import label
from run_phase181_matched_capacity import verify
from run_phase182_capacity_preflight import MODES,jobs,summarize

import json


def read(path):
    return json.loads(path.read_text())


def stats(values):
    return dict(median=median(values),minimum=min(values),maximum=max(values),
                favorable=sum(value<0 for value in values))


def audit(report):
    data=read(report)
    directory=report.with_name(report.stem+"_artifacts")
    manifest=read(directory/"manifest.json")
    if (data["phase"]!="182" or data["status"]!="PASS" or manifest!=data["manifest"]
            or manifest["invariants"]!=invariants() or manifest["jobs"]!=jobs("182")):
        raise ValueError("Phase 182 input or completeness mismatch")
    for path,sha in manifest["scripts"].items():
        if digest(HERE/path)!=sha:
            raise ValueError(f"Campaign source differs: {path}")
    checked=[]
    for job in jobs("182"):
        key=label(job)
        evidence=verify(directory,key,job,manifest)
        if evidence is None:
            raise ValueError(f"Missing checkpoint {key}")
        checkpoint,row=evidence
        if row["dependency_inventory_sha"]!=data["runtime_dependency_sha256"] or row["invariants"]!=manifest["invariants"]:
            raise ValueError(f"Pinned dependency or renderer identity mismatch: {key}")
        checked.append(dict(checkpoint=checkpoint,result=row))
    matrix=summarize(checked,"182")
    if matrix!=data["matrix"]:
        raise ValueError("Verified output differs from recorded summary")
    paired={ref:{key:stats([b["modes"]["preflight"]["paired"][ref][key] for b in matrix])
                 for key in ("first","warm")} for ref in ("phase155","release")}
    absolute={mode:{key:stats([b["modes"][mode][key] for b in matrix]) for key in
                    ("first","warm","transition_cache","transition_live","peak","final_cache")} for mode in MODES}
    candidate=[b["modes"]["preflight"]["preflight_ms"] for b in matrix]
    return dict(status="PASS",workers=len(checked),reused=data["reused"],rgb_pairs=4*2*6,
                paired=paired,absolute=absolute,preflight_ms=stats(candidate),matrix=matrix,
                peak_admitted=max(s["utilization_pct"] for w in checked for s in w["checkpoint"]["gate"]["confirmations"]),
                minimum_free=min(w["checkpoint"]["free_memory_pct"] for w in checked),
                source_sha256=digest(HERE/"phase182_capacity_preflight.py"),raw_sha256=digest(report),
                dependency_sha=data["runtime_dependency_sha256"])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--report",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    result=audit(a.report)
    write_report(a.out,result)
    print("PHASE182 AUDIT PASS",result["workers"],result["rgb_pairs"])
