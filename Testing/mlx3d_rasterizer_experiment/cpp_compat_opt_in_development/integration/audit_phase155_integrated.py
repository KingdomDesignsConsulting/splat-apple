"""CPU-only final audit of source-bound worker manifests, raw hashes and decisions."""
import argparse
import hashlib
import json
from pathlib import Path

from phase140_gpu_lease import verify
from phase147_evidence import indexed, verify_interval
from qualification_common import ROOT, HERE, command, digest, invariants, write_report
from run_phase140_143 import label

RELEASE="006330276a6e6737cea22f7bdd2ce5e21c2286e8"
RELEASE_SHA="e8f9079908e0d08b28f4af125ed544c76d25b23ed572a273b8b20316db7192ec"

def read(path):
    return json.loads(path.read_text())

def validate_provenance(report, manifest, checkpoint, runtime_sha):
    if report.get("invariants") != manifest["invariants"]:
        raise ValueError("Worker source identity mismatch")
    if report.get("dependency_inventory_sha") != runtime_sha:
        raise ValueError("Worker dependency inventory mismatch")
    if type(checkpoint.get("free_memory_pct")) is not int or not 20 <= checkpoint["free_memory_pct"] <= 100:
        raise ValueError("Worker free memory outside qualification")
    verify_interval(checkpoint["gate"]["confirmations"])

def check_phase(path, phase, expected):
    aggregate = read(path)
    if aggregate["status"]!="PASS" or aggregate["phase"]!=phase:
        raise ValueError(f"Phase {phase} is not complete")
    source = path.with_name(path.stem+"_artifacts")
    manifest = read(source/"manifest.json")
    if manifest!=aggregate["manifest"] or manifest["jobs"]!=expected or manifest["invariants"]!=invariants():
        raise ValueError(f"Phase {phase} incompatible manifest")
    for script,sha in manifest["scripts"].items():
        if digest(HERE/script)!=sha:
            raise ValueError(f"Phase {phase} source hash mismatch for {script}")
    actual = []
    for job in expected:
        evidence = verify(source,label(job),job,manifest)
        if evidence is None:
            raise ValueError(f"Missing worker: {label(job)}")
        checkpoint,result=evidence
        validate_provenance(result,manifest,checkpoint,aggregate["runtime_dependency_sha256"])
        row=dict(result=result,checkpoint=checkpoint)
        actual.append(row)
    indexed(actual,expected)
    return aggregate, actual

def audit(integrated, profiles, loader):
    from run_phase150_integrated import summarize as lifecycles
    from run_phase146_reserve_guard import jobs as integration_jobs
    from run_phase154_policy_comparison import jobs as profile_jobs
    integration, irows=check_phase(integrated,"150",integration_jobs("150"))
    profiling, prows=check_phase(profiles,"154",profile_jobs("154"))
    result=lifecycles(irows,"150")
    contract=next(r["result"] for r in irows if r["result"]["job"]["kind"]=="contracts")
    if len(contract["contracts"]["checks"])!=65 or any(
            c["status"]!="PASS" for c in contract["contracts"]["checks"]) or len(contract["boundaries"])!=5:
        raise ValueError("API or dispatch evidence is incomplete")
    source_loader=read(loader)
    if source_loader["status"]!="PASS" or source_loader["invariants"]!=invariants():
        raise ValueError("Fresh loader qualification missing")
    stage=HERE/"qualification_evidence/overnight/phase131_m4_extended_1"
    release={}
    for name in ("legacy","api","performance","retained"):
        directory=stage/name
        saved=read(directory/"checkpoint.json")
        report=directory/saved["attempt"]/"result.json"
        data=read(report)
        if digest(report)!=saved["result_sha256"] or data["status"]!="PASS" or data["invariants"]["adapter_sha256"]!=RELEASE_SHA:
            raise ValueError(f"Retained release proof mismatch: {name}")
        release[name]=digest(report)
    rc, diff, _=command(["git","diff",RELEASE,"--","mlx_gs/renderer/renderer.py","setup.py","setup_mlx.py"])
    if rc or diff:
        raise ValueError("Release legacy routes or packaging changed")
    return dict(status="PASS",runtime=invariants(),experimental_m4_sha256=digest(ROOT/"mlx_gs/renderer/experimental_m4.py"),
                qualified_release=RELEASE,retained_release_evidence=release,loader_sha=digest(loader),
                integration_sha=digest(integrated),profile_sha=digest(profiles),
                contracts=65,dispatch_boundaries=5,transition_bitwise_pairs=4*31,
                gpu_workers=[len(irows),len(prows)],reused=integration["reused"]+profiling["reused"],
                peak_admitted=max(integration["peak_admitted_pct"],profiling["peak_admitted_pct"]),
                minimum_free=min(row["checkpoint"]["free_memory_pct"] for row in irows+prows),
                lifecycle_pairs=result)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for flag in ("integrated","profiles","loader","out"):
        p.add_argument("--"+flag,type=Path,required=True)
    a=p.parse_args()
    result=audit(a.integrated,a.profiles,a.loader)
    write_report(a.out,result)
    print("RESULT PHASE155 PASS",result["gpu_workers"],result["contracts"])
