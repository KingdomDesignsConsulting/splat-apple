"""Rebuild completed Phase 231–260 summaries from unchanged admitted workers."""
import argparse
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

from qualification_common import HERE,digest,invariants,write_report
from run_phase140_143 import label
from run_phase181_matched_capacity import verify,verify_interval
import run_phase231_foundation as foundation


def audit(path):
    d=json.loads(path.read_text())
    stage=d["phase"]
    if stage in ("232","233","234"):
        matrix=foundation
    elif stage=="236":
        import run_phase236_target_loss as matrix
    elif stage=="237":
        import run_phase237_scene_target_cache as matrix
    elif stage in ("256","257","258"):
        import run_phase256_practical as matrix
    elif stage=="259":
        import run_phase259_practical_install as matrix
    else:
        raise ValueError("Unknown practical qualification phase")
    if d["status"]!="PASS":
        raise ValueError("Only complete worker matrices can be audited as passing")

    stored={}
    for entry in d["workers"]:
        r=entry["result"]
        asset=r["result"].get("asset")
        j=r["job"]
        if asset is None:
            continue
        key=j["workload"],j["views"]
        value=(asset["sha"],asset["files"],asset["camera_ids"])
        h=hashlib.sha256(json.dumps(asset["files"],sort_keys=True).encode()).hexdigest()
        if stored.setdefault(key,value)!=value or asset["sha"]!=h or j["asset_sha"]!=h:
            raise ValueError("Archived real input identity differs")
    folder=path.with_name(path.stem+"_artifacts")
    manifest=json.loads((folder/"manifest.json").read_text())
    if manifest!=d["manifest"] or manifest["invariants"]!=invariants():
        raise ValueError("Recorded manifest differs")
    for name,sha in manifest["scripts"].items():
        if digest(HERE/name)!=sha:
            raise ValueError(f"Source identity changed: {name}")
    with patch.object(foundation,"frame_identity",lambda name,num:stored[name,num]):
        jobs=matrix.jobs(stage)
        if jobs!=manifest["jobs"]:
            raise ValueError("Matrix source differs")
        by_name={w["name"]:w for w in d["workers"]}
        if len(by_name)!=len(jobs):
            raise ValueError("Expected a complete worker matrix")
        checked=[]
        for job in jobs:
            name=label(job)
            marker,result=verify(folder,name,job,manifest)
            before=by_name[name]
            if (marker!=before["checkpoint"] or result!=before["result"]
                    or result["invariants"]!=manifest["invariants"]
                    or result["dependency_inventory_sha"]!=d["runtime_dependency_sha256"]):
                raise ValueError(f"Worker provenance differs: {name}")
            if stage=="259":
                nested=result["result"]["installed_worker_gate"]
                samples=nested["confirmations"]
                if (len(samples)!=2 or not 20<=nested["free_memory_pct"]<=100
                        or any(s["status"]!="PASS" or not 0<=s["utilization_pct"]<=35 for s in samples)):
                    raise ValueError("Invalid installed-worker admission")
                verify_interval(samples)
            checked.append(dict(checkpoint=marker,result=result))
        rebuilt=matrix.summarize(checked,stage)
    if rebuilt!=d["matrix"]:
        raise ValueError("Rebuilt summary differs")
    return dict(stage=stage,status="PASS",rows=rebuilt,workers=len(checked),raw_sha=digest(path),
                maximum_admission=max(s["utilization_pct"] for w in checked
                    for s in w["checkpoint"]["gate"]["confirmations"]),
                minimum_free=min(w["checkpoint"]["free_memory_pct"] for w in checked))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("raw",type=Path)
    p.add_argument("out",type=Path)
    args=p.parse_args()
    r=audit(args.raw)
    write_report(args.out,r)
    print("AUDITED",r["stage"],r["workers"],flush=True)
