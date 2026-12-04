"""Rebuild qualified training aggregates without launching GPU workers."""
import argparse
from contextlib import nullcontext
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

from qualification_common import HERE,digest,invariants,write_report
from run_phase140_143 import label
from run_phase181_matched_capacity import verify


def audit(path):
    raw=json.loads(path.read_text())
    phase=raw["phase"]
    binding=nullcontext
    recorded_assets={}
    if phase=="192":
        from run_phase192_training import jobs,summarize
    elif phase=="195":
        from run_phase195_gradients import jobs,summarize
    elif phase=="200":
        import run_phase200_training as training
        jobs,summarize=training.jobs,training.summarize
        for item in raw["workers"]:
            row=item["result"]
            name=row["job"]["workload"]
            if name not in ("fern","bonsai"):
                continue
            asset=row["result"]["asset"]
            files=asset["file_checksums"]
            observed=hashlib.sha256(repr(sorted(files.items())).encode()).hexdigest()
            if observed!=asset["sha"] or observed!=row["job"]["asset_sha"] or len(files)!=6:
                raise ValueError(f"Recorded asset identity mismatch: {name}")
            record=(observed,files,asset["registered"])
            if recorded_assets.setdefault(name,record)!=record:
                raise ValueError(f"Conflicting asset records: {name}")
        def binding():
            return patch.object(training,"asset_identity",recorded_assets.__getitem__)
    else:
        raise ValueError("Unknown training evidence phase")
    folder=path.with_name(path.stem+"_artifacts")
    manifest=json.loads((folder/"manifest.json").read_text())
    with binding():
        expected=jobs(phase)
    if (raw["status"]!="PASS" or raw["manifest"]!=manifest or manifest["jobs"]!=expected
            or manifest["invariants"]!=invariants()):
        raise ValueError("Unexpected training evidence manifest")
    for name,sha in manifest["scripts"].items():
        if digest(HERE/name)!=sha:
            raise ValueError(f"Source digest changed for {name}")
    workers=[]
    for job in expected:
        key=label(job)
        checkpoint,result=verify(folder,key,job,manifest)
        if (result["invariants"]!=manifest["invariants"] or
                result["dependency_inventory_sha"]!=raw["runtime_dependency_sha256"]):
            raise ValueError(f"Worker source or dependency identity mismatch: {key}")
        name=job["workload"]
        if name in recorded_assets:
            a=result["result"]["asset"]
            if (a["sha"],a["file_checksums"],a["registered"])!=recorded_assets[name]:
                raise ValueError(f"Asset evidence differs from verified checkpoint: {key}")
        workers.append(dict(checkpoint=checkpoint,result=result))
    with binding():
        summary=summarize(workers,phase)
    if summary!=raw["matrix"]:
        raise ValueError("Training aggregate fails independent reconstruction")
    return dict(phase=phase,status="PASS",new=raw["executed_verified"],reused=raw["reused"],
                max_gpu=max(r["utilization_pct"] for w in workers for r in w["checkpoint"]["gate"]["confirmations"]),
                min_free=min(w["checkpoint"]["free_memory_pct"] for w in workers),
                sources=manifest["scripts"],dependency_sha256=raw["runtime_dependency_sha256"],
                raw_sha256=digest(path),matrix=summary)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    result=audit(args.raw)
    write_report(args.out,result)
    print("AUDITED",result["phase"],result["new"],result["max_gpu"],result["min_free"])
