"""Reopen retained Phase 381 projection-fork arrays and measured samples on CPU."""
import argparse
from datetime import datetime
import json
from pathlib import Path
from statistics import median

import numpy as np

from audit_phase345_347_process_outputs import HERE, check, covered_source, digest, gate, read

FIELDS=("rgb","means","scales","quaternions","opacities","sh_coeffs")
ROWS={"kitchen":[713],"room":[298,2209]}
SCENARIOS=("loss","signed","signed-forced-empty")
SOURCE = "a5d9f768e120a190c75eac898209e3f237d11a30"
TREE = "26266f6b40f2c0383733557671225f38852c2596"

def exact(a,b):
    return a.shape==b.shape and a.dtype==b.dtype and a.tobytes()==b.tobytes()

def audit(report, prev):
    r=read(report)
    f=report.with_name(report.stem+"_artifacts")
    manifest, locks=r["manifest"],r["lock_events"]
    check(r["status"]=="PASS" and r["phase"]==manifest["phase"]=="381" and r["executed_verified"]==1
          and r["reused"]==0 and len(r["workers"])==len(manifest["jobs"])==1
          and manifest==read(f/"manifest.json") and read(f/"wheel_cache_manifest.json")==read(HERE/"wheels.json")
          and [e["event"] for e in locks]==["acquired","owner_closed"] and locks[0]["pid"]==locks[1]["pid"],
          "Unexpected campaign or exclusive lease proof")
    covered_source(manifest,TREE)
    wrapped,=r["workers"]
    base=f/wrapped["name"]
    proof,mark=read(base.with_suffix(".json")),read(base.with_suffix(".checkpoint.json"))
    result=proof["result"]
    check(proof==wrapped["result"] and mark==wrapped["checkpoint"] and proof["status"]=="PASS"
          and result==r["matrix"] and mark["manifest"]==manifest and mark["returncode"]==0
          and proof["job"]==mark["job"]==manifest["jobs"][0] and proof["job"]["gpu_ceiling"]==15
          and proof["dependency_inventory_sha"]==r["runtime_dependency_sha256"]
          and mark["log_sha"]==digest(base.with_suffix(".log"))
          and mark["report_sha"]==digest(base.with_suffix(".json"))
          and result["training_updates"]==result["image_pixel_reads"]==0, "Worker source, archive or scope differs")
    admission=gate(mark)
    check(datetime.fromisoformat(locks[0]["utc"])<datetime.fromisoformat(mark["gate"]["confirmations"][0]["utc"])
          <datetime.fromisoformat(mark["completed_utc"])<datetime.fromisoformat(locks[1]["utc"])
          and max(admission)==r["peak_admitted_pct"]<=15, "Worker lease and admission differs")
    output=f/"phase381_projection_fork_outputs.npz"
    check(digest(output)==result["outputs_sha256"]==proof["output_checksums"]["native_outputs"], "Arrays archive hash differs")
    prev_proof=read(HERE/"phase375_integrated_directional_vjp_readback.json")
    parity, timing=result["parity"],result["timings"]
    review={}
    with np.load(output,allow_pickle=False) as data:
        check(set(parity)=={f"{scene}-{trial}" for scene in ROWS for trial in SCENARIOS},"Expected six cases")
        for scene, rows in ROWS.items():
            previous=prev/f"phase375_{scene}_integrated_vjp.npz"
            check(digest(previous)==prev_proof["cases"][scene]["archive_sha256"],"Prior dataset archive hash differs")
            with np.load(previous,allow_pickle=False) as retained:
                for kind in SCENARIOS:
                    label=f"{scene}-{kind}"
                    trial=parity[label]
                    paired={field:[data[f"{label}_{arm}_{field}"] for arm in ("v4","fork")] for field in FIELDS}
                    equal={field:exact(*values) for field,values in paired.items()}
                    compare_kind=kind if kind in ("loss","signed") else "signed"
                    prev_baseline_arm="v4" if compare_kind==kind else "v3"
                    prev_baseline={field:exact(paired[field][0],retained[f"{compare_kind}_{prev_baseline_arm}_{field}"])
                                   for field in FIELDS}
                    check(all(prev_baseline.values()), "Prior frozen baseline bytes differ")
                    expected=[rows] if compare_kind==kind else []
                    traces_match=trial["observed_pullback_rows"]=={"v4":expected,"fork":expected}
                    finite=all(np.isfinite(value).all() for pair in paired.values() for value in pair)
                    gate_pass=all(equal.values()) and finite and traces_match
                    check(equal==trial["exact"] and gate_pass==trial["passed"]
                          and trial["expected_pullback_rows"]==expected,"Device exactness report differs")
                    changed={field:int(np.count_nonzero(a.view(np.uint32)!=b.view(np.uint32)))
                             for field,(a,b) in paired.items()}
                    review[label]=dict(passed=gate_pass,changed=changed,retained_baseline=prev_baseline,trace=traces_match)
                    if label in timing:
                        samples=timing[label]["samples"]
                        check(expected and len(samples["v4"])==len(samples["fork"])==5
                              and all(v>0 for seq in samples.values() for v in seq)
                              and timing[label]["medians"]=={k:median(v) for k,v in samples.items()},
                              "Retained measured sample median differs")
                        review[label]["medians_sec"]=timing[label]["medians"]
                        review[label]["paired_ratio"]=median(b/a for a,b in zip(samples["v4"],samples["fork"],strict=True))
        if result["timing_mismatch"] is not None:
            mismatch=result["timing_mismatch"]
            label, arm=mismatch["case"],mismatch["role"]
            diff={field:exact(data[f"{label}_v4_{field}"],data[f"timing_miss_{label}_{arm}_{field}"]) for field in FIELDS}
            check(diff==mismatch["exact"] and not all(diff.values()),"Timing mismatch archive differs")
        all_exact=all(e["passed"] for e in review.values())
        check(result["exact_gate"]==result["timed_after_exact_gate"]==all_exact
              and (all_exact or not timing and result["timing_mismatch"] is None)
              and result["timing_complete"]==(len(timing)==4 and result["timing_mismatch"] is None),
              "Numerical gate and timing decision differ")
    resource = result["resources"]
    check(len(resource) == 2 and all(entry["free_pct"] >= 20 and entry["allocator"]["active"] +
          entry["allocator"]["cache"] <= 13*2**30 for entry in resource), "Resource gate differs")
    return dict(phase=381,status="VERIFIED",report_sha256=digest(report),source_tree=TREE,source_commit=SOURCE,
                verified_source_files=len(manifest["scripts"]),native_outputs_sha256=digest(output),
                exact_gate=result["exact_gate"],timing_complete=result["timing_complete"],
                timing_mismatch=result["timing_mismatch"],gpu_admission_readings=admission,
                peak_allocator_bytes=max(entry["allocator"]["peak"] for entry in resource),
                process_rss_bytes=max(entry["allocator"]["rss"] for entry in resource),
                minimum_sampled_free_pct=min(entry["free_pct"] for entry in resource),cases=review)

def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for option in ("report", "phase375-artifacts", "out"):
        cli.add_argument(f"--{option}", type=Path, required=True)
    args = cli.parse_args()
    verified = audit(args.report, args.phase375_artifacts)
    with args.out.open("x") as stream:
        json.dump(verified, stream, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
