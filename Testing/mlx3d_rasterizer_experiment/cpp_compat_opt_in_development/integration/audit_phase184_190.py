"""Rebuild a campaign qualification from untouched checkpoints."""
import argparse
import json
from pathlib import Path

from qualification_common import HERE, digest, invariants, write_report
from run_phase140_143 import label
from run_phase181_matched_capacity import verify
from run_phase183_preflight_lifecycle import DEPENDENCIES


def read(path):
    return json.loads(path.read_text())


def methods(phase):
    if phase=="184":
        from run_phase184_history_attribution import jobs, summarize
    elif phase=="185":
        from run_phase185_adaptive_capacity import jobs, summarize
    elif phase=="186":
        from run_phase186_scene_transitions import jobs, summarize
    elif phase=="187":
        from run_phase187_188_gpu_geometry import jobs, summarize
    elif phase=="188":
        from run_phase188_compaction_transfer import jobs, summarize
    elif phase=="189":
        from run_phase189_exact_culling import jobs, summarize
    elif phase=="190":
        from run_phase190_final_contracts import jobs, summarize
    else:
        raise ValueError(f"No verifier for phase {phase}")
    return jobs, summarize


def audit(path):
    report=read(path)
    phase=report["phase"]
    jobs,summarize=methods(phase)
    directory=path.with_name(path.stem+"_artifacts")
    manifest=read(directory/"manifest.json")
    if (report["status"]!="PASS" or manifest!=report["manifest"] or
            manifest["jobs"]!=jobs(phase) or manifest["invariants"]!=invariants()):
        raise ValueError("Input is not complete or does not identify the verified renderer")
    for script,sha in manifest["scripts"].items():
        if digest(HERE/script)!=sha:
            raise ValueError(f"Source identity mismatch for {script}")
    checked=[]
    for job in jobs(phase):
        name=label(job)
        evidence=verify(directory,name,job,manifest)
        if evidence is None:
            raise ValueError(f"Missing checkpoint {name}")
        checkpoint,result=evidence
        if result["invariants"]!=manifest["invariants"] or result["dependency_inventory_sha"]!=DEPENDENCIES:
            raise ValueError(f"Renderer or dependencies differ for {name}")
        checked.append(dict(checkpoint=checkpoint,result=result))
    for record in (w for w in checked if w["result"]["job"]["kind"]=="contracts"):
        import hashlib
        result=record["result"]
        encoded=(json.dumps(result["contracts"],indent=2)+"\n").encode()
        if hashlib.sha256(encoded).hexdigest()!=result["output_checksums"]["contract_detail"]:
            raise ValueError("Embedded contract evidence did not match its recorded digest")
    computed=summarize(checked,phase)
    if computed!=report["matrix"]:
        raise ValueError("Verified inputs do not reproduce the parent aggregate")
    return dict(phase=phase,status="PASS",results=computed,workers=len(checked),
        new_workers=report["executed_verified"],reused_workers=report["reused"],
        highest_gpu_admission=max(r["utilization_pct"] for w in checked
                                  for r in w["checkpoint"]["gate"]["confirmations"]),
        lowest_free_memory=min(w["checkpoint"]["free_memory_pct"] for w in checked),
        sources=manifest["scripts"],invariants=manifest["invariants"],
        dependencies=DEPENDENCIES,raw_sha256=digest(path))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    result=audit(args.raw)
    write_report(args.out,result)
    print("VERIFIED",result["phase"],result["workers"])
