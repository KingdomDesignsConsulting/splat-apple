"""CPU-only verification of source-bound Phases 164 through 170 evidence."""
import argparse
import hashlib
import json
from pathlib import Path
from audit_phase155_integrated import audit as baseline_audit, check_phase
from qualification_common import HERE, digest, write_report
from run_phase164_dense import jobs as dense_jobs, summarize as dense_matrix
from run_phase166_168_workloads import jobs as work_jobs, summarize as work_matrix
from phase147_evidence import indexed


def read(path):
    return json.loads(path.read_text())


def verify_report(path,phase,jobs,summarize):
    saved,rows=check_phase(path,phase,jobs)
    ordered_tags={}
    for worker in rows:
        result=worker["result"]
        if "frames" not in result:
            continue
        typed=result["job"]
        key=(typed["workload"],typed["block"])
        tags=[frame["tag"] for frame in result["frames"]]
        if ordered_tags.setdefault(key,tags)!=tags:
            raise ValueError(f"Phase {phase} paired frame order differs for {key}")
    if summarize(rows,phase)!=saved["matrix"]:
        raise ValueError(f"Phase {phase} derived metrics differ from raw evidence")
    return saved,rows


def verify_wheel_evidence(path,build):
    record=read(build)
    if record["status"]!="PASS" or any(s["returncode"] for s in record["steps"]):
        raise ValueError("Independent artifact build did not pass")
    sha=record["artifact"]["sha256"]
    job=dict(kind="wheel",workload="installed",density="small",block=0,mode="phase155",
             seed=8670,wheel_sha256=sha)
    saved,rows=check_phase(path,"169",[job])
    result,=indexed(rows,[job]).values()
    if result["artifact"]!=record["artifact"] or set(result["output_checksums"])!={"installed","valid_retry"}:
        raise ValueError("Installed artifact and build evidence differ")
    return saved,rows


def run(args):
    p=args.evidence
    result={}
    def retain(phase,path,saved,rows,pairs):
        result[phase]=dict(workers=len(rows),reused=saved["reused"],bitwise_pairs=pairs,
                           sha256=digest(path),dependency_sha=saved["runtime_dependency_sha256"],
                           peak_gpu=saved["peak_admitted_pct"],
                           minimum_free=min(row["checkpoint"]["free_memory_pct"] for row in rows))
    path=p/args.dense
    saved,rows=verify_report(path,"164",dense_jobs("164"),dense_matrix)
    retain("164",path,saved,rows,9*len(saved["matrix"]))
    for phase,name in (("166",args.real),("167",args.soak),("168",args.scale)):
        path=p/name
        saved,rows=verify_report(path,phase,work_jobs(phase),work_matrix)
        retain(phase,path,saved,rows,sum(row.get("frame_pairs",0) for row in saved["matrix"]))
        if phase=="167":
            row=rows[0]["result"]
            result[phase].update(completed=row["completed"],frames=row["frame_count"],seconds=row["seconds"])
            folder=path.with_name(path.stem+"_artifacts")
            summaries=[read(proof) for proof in sorted(folder.glob("soak_*.partial.json"))]
            if sum(s["frames"] for s in summaries)!=row["frame_count"] or any(
                    s["frames"]!=len(s["frame_ms"]) for s in summaries):
                raise ValueError("Sustained checkpoints disagree with the completed session")
    if args.install:
        path=p/args.install
        saved,rows=verify_wheel_evidence(path,p/args.build)
        retain("169",path,saved,rows,2)
    prior=(p/"phase163_prior_audit.json").read_bytes()
    git_header=f"blob {len(prior)}\0".encode()
    if hashlib.sha1(git_header+prior).hexdigest()!="7293b0bb4828c6158b6ee934817467901ed33d06":
        raise ValueError("Retained Phase 163 evidence does not match its verified GitHub blob")
    rank=json.loads(prior)
    if rank["status"]!="PASS" or rank["phases"]["158"]["stable_sort_cases"]!=396:
        raise ValueError("Missing retained rank-width reference")
    old=HERE/"qualification_evidence/phase147_155"
    retained=baseline_audit(old/"phase150_integrated_1.json",old/"phase154_policy_1.json",old/"phase155_loader_1.json")
    return dict(status="PASS",matrices=result,retained=retained,
                rank8_source=rank["rank8_native_sha256"],rank8_stable_cases=396,
                rank8_audit_sha=digest(p/"phase163_prior_audit.json"))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence",type=Path,required=True)
    for key,value in (("dense","phase164_dense_1.json"),("real","phase166_real_1.json"),
                      ("soak","phase167_soak_1.json"),("scale","phase168_scale_1.json"),
                      ("build","phase169_build_1.json"),("install",None)):
        parser.add_argument("--"+key,default=value)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    report=run(args)
    write_report(args.out,report)
    print("RESULT PHASE170 CPU AUDIT PASS",report["matrices"],flush=True)
