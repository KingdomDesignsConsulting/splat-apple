"""Rebuild the qualification from checked workers and fit a bounded slot model."""
import argparse
import json
from pathlib import Path
from statistics import median
from types import SimpleNamespace

from audit_phase155_integrated import check_phase
from audit_phase170_campaign import run as audit_previous
from qualification_common import HERE, digest, write_report
from run_phase171_history import jobs as history_jobs, summarize as history_summary
from run_phase175_180_architecture import jobs as replay_jobs, summarize as replay_summary


def read(path):
    return json.loads(path.read_text())


def milliscale(actual,predicted):
    return None if not actual else 100*(predicted-actual)/actual


def model(evidence,history,replay):
    sweep=read(evidence/"phase168_scale_1.json")
    calibration=[]
    for worker in sweep["workers"]:
        data=worker["result"]
        if data["job"]["mode"]!="phase155":
            continue
        warm=data["frames"][1:]
        slots=median(f["counts"]["sorted"] for f in warm)
        peak=max(f["memory"]["peak"] for f in warm)
        latency=median(f["wall_ms"] for f in warm)
        if slots>=2**22:
            calibration.append(dict(workload=data["job"]["workload"],slots=slots,peak=peak,latency=latency))
    per_slot=median(r["peak"]/r["slots"] for r in calibration)
    time_per_slot=median(r["latency"]/r["slots"] for r in calibration)
    bounds=(min(r["slots"] for r in calibration),max(r["slots"] for r in calibration))
    validation=[]
    prediction_errors={"repeated":[],"transition":[]}
    def score(label,row):
        counts=row["counts"]
        slots=counts.get("sorted",0)
        if slots<2**22:
            return
        ptr=dict(case=label,slots=slots,in_range=bounds[0]<=slots<=bounds[1],
                 peak_pct=milliscale(row["memory"]["peak"],slots*per_slot),
                 time_pct=milliscale(row["ms"],slots*time_per_slot))
        validation.append(ptr)
    for entry in history:
        data=entry["result"]
        if data["job"]["mode"]!="phase155":
            continue
        prev=data["history"][-1]["counts"]["active"]
        first=data["frames"][0]
        prediction_errors["transition"].append(milliscale(first["counts"]["active"],prev))
        for frame in data["frames"][1:]:
            score("dense_history",dict(frame,ms=frame["wall_ms"]))
    for entry in replay:
        data=entry["result"]
        if data["job"]["kind"]!="replay":
            continue
        rows=data["frames"]
        prediction_errors["repeated"].append(milliscale(rows[1]["modes"]["phase155"]["counts"].get("active",0),
            rows[0]["modes"]["phase155"]["counts"].get("active",0)))
        for row in rows[1:]:
            score(data["job"]["workload"],row["modes"]["phase155"])
    return dict(calibration=calibration,bytes_per_slot=per_slot,milliseconds_per_slot=time_per_slot,
                bounds=bounds,validation=validation,duplicate_prediction_pct=prediction_errors)


def verify(args):
    evidence=args.evidence
    h,hrows=check_phase(evidence/args.history,"171",history_jobs("171"))
    r,rrows=check_phase(evidence/args.replay,"180",replay_jobs("180"))
    if history_summary(hrows,"171")!=h["matrix"] or replay_summary(rrows,"180")!=r["matrix"]:
        raise ValueError("Summary and raw checkpoint evidence differ")
    contract=next(w["result"] for w in rrows if w["result"]["job"]["kind"]=="contracts")
    if len(contract["contracts"]["checks"])!=65 or any(c["status"]!="PASS" for c in contract["contracts"]["checks"]):
        raise ValueError("Wrapper API evidence behind gate is incomplete")
    contract_dir=(evidence/args.replay).with_suffix("").with_name(Path(args.replay).stem+"_artifacts")
    if contract["output_checksums"]["contract_detail"]!=digest(contract_dir/"phase180_contract_detail.json"):
        raise ValueError("Raw API contract digest differs")
    frames=[]
    repeats=0
    for worker in rrows:
        raw=worker["result"]
        if raw["job"]["kind"]!="replay":
            continue
        sequence=raw["replay"]
        if [f["tag"] for f in sequence]!=[f["tag"] for f in raw["frames"]]:
            raise ValueError("Replay and RGB frame identities differ")
        first,second=sequence[:2]
        comparable=("w2c","resolution","intrinsics","background")
        if not all(first[key]==second[key] for key in comparable) or raw["frames"][0]["rgb"]!=raw["frames"][1]["rgb"]:
            raise ValueError("Repeated replay frame did not reproduce")
        repeats+=1
        if not {"slots","duplicates","pixels","scene","successful_snapshot"}<=raw["budget"].keys():
            raise ValueError("Budget tests incomplete")
        frames.extend(raw["frames"])
    previous=HERE/"qualification_evidence/phase164_170"
    frozen=audit_previous(SimpleNamespace(evidence=previous,dense="phase164_dense_1.json",real="phase166_real_1.json",
        soak="phase167_soak_1.json",scale="phase168_scale_1.json",install="phase169_install_2.json",
        build="phase169_build_1.json"))
    if frozen!=read(previous/"phase170_audit_1.json"):
        raise ValueError("Phase 170 source-bound audit changed")
    return dict(status="PASS",fresh_api=65,workers=[len(hrows),len(rrows)],
                bitwise_history=56,bitwise_replay=2*len(frames),prototype_exact_matches=sum(
                    row["exact_culling_parity"] for row in frames),prototype_frames=len(frames),deterministic_repeats=repeats,
                reused=h["reused"]+r["reused"],
                peak_admitted=max(h["peak_admitted_pct"],r["peak_admitted_pct"]),
                min_free=min(w["checkpoint"]["free_memory_pct"] for w in hrows+rrows),
                history_sha=digest(evidence/args.history),replay_sha=digest(evidence/args.replay),
                runtime_dependency_sha=r["runtime_dependency_sha256"],retained=frozen,
                model=model(previous,hrows,rrows))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--evidence",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--history",default="phase171_history_1.json")
    p.add_argument("--replay",default="phase180_architecture_1.json")
    args=p.parse_args()
    result=verify(args)
    write_report(args.out,result)
    print("RESULT PHASE180 CPU AUDIT PASS",result["workers"],result["prototype_exact_matches"])
