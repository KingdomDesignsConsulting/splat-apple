"""Verify archived adaptive-training checkpoints and reconstruct their summaries."""
from contextlib import nullcontext
import argparse
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

from qualification_common import HERE,digest,invariants,write_report
from run_phase140_143 import label
from run_phase181_matched_capacity import verify


def audit(path):
    parent=json.loads(path.read_text())
    phase=parent["phase"]
    old_marker=(phase=="207" and parent["status"]=="FAIL"
                and parent.get("error")=="ValueError: Invalid frame checksum")
    if parent["status"]!="PASS" and not old_marker:
        raise ValueError("Campaign has no complete matrix")
    if phase=="206":
        import run_phase206_loss as matrix
    elif phase=="207":
        import run_phase207_tile_expansion as matrix
    elif phase=="218":
        import run_phase218_growth as matrix
    elif phase=="225":
        import run_phase225_training_repeat as matrix
    elif phase in ("226","227","228"):
        import run_phase226_integrated as matrix
    elif phase=="229":
        import run_phase229_training_install as matrix
    else:
        import run_phase201_foundation as matrix
    saved={}
    for item in parent["workers"]:
        row=item["result"]
        a=row["result"].get("asset")
        if a is None:
            continue
        name=row["job"]["workload"]
        expected=hashlib.sha256(json.dumps(a["files"],sort_keys=True).encode()).hexdigest()
        value=(a["sha"],a["files"],a["camera_ids"])
        if expected!=a["sha"] or expected!=row["job"]["asset_sha"] or saved.setdefault(name,value)!=value:
            raise ValueError("Unexpected asset identity")
    def bound():
        return patch.object(matrix,"assets",saved.__getitem__) if saved else nullcontext()
    with bound():
        expected=matrix.jobs(phase)
    folder=path.with_name(path.stem+"_artifacts")
    manifest=json.loads((folder/"manifest.json").read_text())
    if manifest!=parent["manifest"] or manifest["jobs"]!=expected or manifest["invariants"]!=invariants():
        raise ValueError("Recorded manifest differs")
    for name,sha in manifest["scripts"].items():
        source=(path.with_name("phase207_original_runner.py")
                if old_marker and name=="run_phase207_tile_expansion.py" else HERE/name)
        if digest(source)!=sha:
            raise ValueError(f"Source identity changed for {name}")
    checked=[]
    original_workers={entry["name"]:entry for entry in parent["workers"]}
    if len(original_workers)!=len(expected):
        raise ValueError("Parent did not record every worker")
    for job in expected:
        marker,row=verify(folder,label(job),job,manifest)
        before=original_workers[label(job)]
        if before["checkpoint"]!=marker or before["result"]!=row:
            raise ValueError("Parent and source checkpoint disagree")
        if row["invariants"]!=manifest["invariants"] or row["dependency_inventory_sha"]!=parent["runtime_dependency_sha256"]:
            raise ValueError("Worker dependency or source identity differs")
        if job["workload"] in saved:
            a=row["result"]["asset"]
            if (a["sha"],a["files"],a["camera_ids"])!=saved[job["workload"]]:
                raise ValueError("Worker asset identity differs")
        if old_marker and job["kind"]=="tile_parity":
            marker_name="actual_list_cap"
            cap={"case":marker_name,"interactions":16_777_216,"max_abs":{},"rgb_sha":"not-allocated"}
            if row["result"]["parity"][-1]!=cap or row["output_checksums"].get(marker_name)!="not-allocated":
                raise ValueError("Unexpected original allocation-rejection marker")
            row=dict(row,output_checksums={k:v for k,v in row["output_checksums"].items() if k!=marker_name})
        checked.append(dict(result=row,checkpoint=marker))
    with bound():
        rebuilt=matrix.summarize(checked,phase)
    if not old_marker and rebuilt!=parent["matrix"]:
        raise ValueError("Audited matrix differs from original")
    return dict(phase=phase,status="PASS",raw_status=parent["status"],
                aggregation_repair="omit the non-frame cap marker from frame checksums" if old_marker else None,
                rows=rebuilt,workers=len(checked),reused=parent["reused"],
                max_gpu=max(s["utilization_pct"] for r in checked for s in r["checkpoint"]["gate"]["confirmations"]),
                min_free=min(r["checkpoint"]["free_memory_pct"] for r in checked),
                dependency_sha=parent["runtime_dependency_sha256"],raw_sha=digest(path))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("raw",type=Path)
    p.add_argument("out",type=Path)
    args=p.parse_args()
    report=audit(args.raw)
    write_report(args.out,report)
    print("AUDITED",report["phase"],report["workers"])
