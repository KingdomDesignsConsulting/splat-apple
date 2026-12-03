"""Rebuild campaign correctness results from original checkpointed evidence."""
import argparse
import ast
import hashlib
from pathlib import Path

from audit_phase155_integrated import check_phase, audit as audit_frozen
from qualification_common import HERE, digest, write_report
from run_phase156_157_isolated import jobs as isolated_jobs, summarize as isolated_summary
from run_phase158_rank_width import jobs as rank_jobs, summarize as rank_summary
from run_phase159_163_lifecycle import jobs as lifecycle_jobs, summarize as lifecycle_summary


def rank8_snapshot():
    recipe = ast.parse((HERE/"phase159_rank8_candidate.py").read_text())
    derive = next(node for node in recipe.body
                  if isinstance(node, ast.FunctionDef) and node.name=="derive")
    values = {"hashlib": hashlib}
    for statement in recipe.body:
        if isinstance(statement,ast.Assign):
            target = statement.targets[0]
            if isinstance(target,ast.Name) and target.id in ("BASE_SHA","SNAPSHOT_SHA"):
                values[target.id] = ast.literal_eval(statement.value)
    exec(compile(ast.Module(body=[derive],type_ignores=[]),"<rank8-recipe>","exec"),values)
    source = values["derive"]((HERE/"mlx3d/splatting/fast.py").read_bytes())
    sha = hashlib.sha256(source).hexdigest()
    if sha != values["SNAPSHOT_SHA"]:
        raise ValueError("Rank8 derived source digest differs")
    return sha


def audit_sparse_and_moderate(path, phase):
    saved, rows = check_phase(path, phase, isolated_jobs(phase))
    rebuilt = isolated_summary(rows, phase)
    if rebuilt != saved["matrix"]:
        raise ValueError(f"Phase {phase} recorded summaries differ from checkpoints")
    parity = sum(len(row["result"]["output_checksums"]) for row in rows
                 if row["result"]["job"]["mode"] != ("release" if phase == "156" else "prior"))
    return saved, rows, parity


def audit(args):
    runs = []
    for phase, path in (("156", args.sparse), ("157", args.moderate)):
        saved, rows, parity = audit_sparse_and_moderate(path, phase)
        runs.append((phase, path, saved, rows, parity, 0))
    if args.rank is not None:
        saved, rows = check_phase(args.rank, "158", rank_jobs("158"))
        if rank_summary(rows, "158") != saved["matrix"]:
            raise ValueError("Phase 158 recorded summaries differ from checkpoints")
        cases = sum(row["result"]["sort_cases"] for row in rows)
        frames = sum(len(row["result"]["output_checksums"]) for row in rows)-cases
        runs.append(("158", args.rank, saved, rows, frames, cases))
    saved, rows = check_phase(args.lifecycle, "163", lifecycle_jobs("163"))
    if lifecycle_summary(rows, "163") != saved["matrix"]:
        raise ValueError("Phase 163 recorded summaries differ from checkpoints")
    candidate = rank8_snapshot()
    contract = next(row["result"] for row in rows if row["result"]["job"]["kind"]=="contracts")
    if (len(contract["contracts"]["checks"])!=65
            or any(check["status"]!="PASS" for check in contract["contracts"]["checks"])
            or len(contract["boundaries"])!=10):
        raise ValueError("Rank8 candidate contracts or native boundary checks incomplete")
    for row in rows:
        report=row["result"]
        if report["job"]["mode"]=="rank8" and report["candidate_native_sha256"]!=candidate:
            raise ValueError("Rank8 worker did not exercise the derived source identity")
    count = sum(block["frames"]*2 for block in saved["matrix"])+len(contract["boundaries"])
    runs.append(("163", args.lifecycle, saved, rows, count, 0))

    baseline = HERE / "qualification_evidence" / "phase147_155"
    retained = audit_frozen(baseline/"phase150_integrated_1.json",
                            baseline/"phase154_policy_1.json",
                            baseline/"phase155_loader_1.json")
    if retained["status"] != "PASS":
        raise ValueError("Phase 155 source-identical proof did not verify")
    return dict(status="PASS", frozen=retained, fresh_candidate_contracts=65, fresh_candidate_boundaries=10,
                rank8_native_sha256=candidate, rank8_adapter_sha256=digest(HERE/"phase159_rank8_candidate.py"),
                phases={phase:dict(workers=len(rows), frames=count, stable_sort_cases=cases,
                                   report_sha256=digest(path),
                                   runtime_dependency_sha256=saved["runtime_dependency_sha256"],
                                   peak_gpu_pct=saved["peak_admitted_pct"],
                                   minimum_free_pct=min(row["checkpoint"]["free_memory_pct"] for row in rows),
                                   reused=saved["reused"])
                        for phase,path,saved,rows,count,cases in runs})


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("sparse","moderate","lifecycle","out"):
        parser.add_argument("--"+name,type=Path,required=True)
    parser.add_argument("--rank",type=Path)
    args=parser.parse_args()
    result=audit(args)
    write_report(args.out,result)
    print("RESULT PHASE163 CPU AUDIT PASS",result["phases"])
