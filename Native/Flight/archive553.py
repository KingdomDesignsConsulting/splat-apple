"""Aggregate Kitchen archival metrics. Only pinned JSON is consumed. No image access."""
import argparse
from collections import Counter
from hashlib import sha256
import json
import math
import os
from pathlib import Path
from statistics import mean, median

DOC = Path(__file__).resolve().parents[2] / (
    "Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration/phase291_320")
SPLIT = "9852514bfa8cad69bd78e760749eda4ad20c894e4d650803c0d8afa38f94fdaa"
ORACLE = "cbee9a0555775cf3dec6d59ed8347254aa05b7b2c4b82ef92a4e6328b416651f"
COMPANION = "61ec5441a5f526886a0624a6a7a39cf9c276edaa5975999a784efbf499b35f92"


def check(ok, message):
    if not ok:
        raise ValueError(message)


def read(path, pin):
    check(path.is_file() and not path.is_symlink() and path.suffix == ".json", "Expected JSON receipt")
    payload = path.read_bytes()
    check(sha256(payload).hexdigest() == pin, "Receipt digest mismatch")
    return json.loads(payload)


def metrics(record, expected):
    rows = record["per_view"]
    check([r["view"] for r in rows] == expected and len(expected) == len(set(expected)) == 12,
          "Camera order or membership changed")
    result = {k: mean(r[k] for r in rows) for k in ("psnr","ssim")}
    check(all(math.isfinite(value) and abs(value-record[k]) < 1e-10 for k,value in result.items()),
          "Arithmetic mean mismatch")
    return result


def development(args, poses):
    oracle = read(args.oracle, ORACLE)
    companion = read(args.companion, COMPANION)
    check(oracle["status"]=="PASS" and oracle["image_reads"]==0 and
          companion["localization_sha256"]==poses["receipt_sha256"] and companion["development_views"]==12
          and companion["size"]==[640,480], "Development companion")
    states = set()
    rows = []
    for seed,path,control in zip((20402,20403),args.scores,oracle["seeds"],strict=True):
        report = read(path,control["score_sha256"])
        job, = report["manifest"]["jobs"]
        matrix = report["matrix"]
        ids = [job["initial_state_sha256"], *job["checkpoint_sha256"]]
        check(report["status"]=="PASS" and report["lock_events"][-1]["event"]=="owner_closed"
              and report["executed_verified"]==1 and not report["reused"] and control["seed"]==job["seed"]==seed
              and job["training_report_sha256"]==control["train_sha256"]
              and job["companion_receipt_sha256"]==control["companion_sha256"]==COMPANION
              and job["companion_manifest_sha256"]==companion["development_manifest_sha256"]
              and matrix["final_image_reads"]==matrix["training_target_reads"]==0
              and matrix["development_target_reads"]==12 and ids==control["identities"]
              and len(set(ids))==len(matrix["scores"])==11 and states.isdisjoint(ids), "Score lineage")
        states.update(ids)
        points = []
        for step, key in zip(range(0,601,60),ids,strict=True):
            cell = matrix["scores"][key]
            result = metrics(cell,[f"dev-{i:04d}" for i in range(12)])
            check(cell["step"]==step and result==control["means"][key] and
                  all(r["mse"]>=0 and -10*math.log10(max(1e-10,r["mse"]))==r["psnr"]
                      for r in cell["per_view"]), "Development score")
            points.append(dict(step=step,**result))
        crossing = next(p["step"] for p in points if p["psnr"]>=points[0]["psnr"]+3.0103
                        and p["ssim"]>=points[0]["ssim"])
        check(crossing==control["crossing_step"]==matrix["quality"]["crossing_step"]==240,
              "Discrete crossing")
        rows.append(dict(seed=seed, phase=report["phase"], score_sha256=control["score_sha256"],
                         training_sha256=control["train_sha256"], initial=points[0], endpoint=points[-1],
                         first_crossing=points[4]))
    return dict(size=[640,480], views=12, distinct_states=len(states), observations_per_seed=11,
                per_view_scores=12*len(states), interval=60, seeds=rows, oracle_sha256=ORACLE,
                companion_sha256=COMPANION, qualification="Archived directional v4 training only")


def sealed(path, poses, expected):
    old = read(DOC/"phase334_kitchen_final_readback.json",
               "33f093a6007c7af5823c13dd6568f9a80a05edef9ecd9afa90e1aaa2904c6b40")
    report = read(path,old["report_sha256"])
    verdict = report["matrix"]
    check(report["status"]=="PASS" and verdict==old["decision"] and old["physical_workers"]==3
          and not verdict["qualified"] and not verdict["gates"]["elapsed"]
          and old["localization_sha256"]==poses["receipt_sha256"]
          and old["scoring_selection_sha256"]==poses["scoring_selection_sha256"], "Archived comparison")
    count = 0
    for seed,worker in zip((20402,20403,20404),report["workers"],strict=True):
        job = worker["result"]["job"]
        sample = worker["result"]["result"]
        check(job["seed"]==seed and job["selection_sha256"]==old["scoring_selection_sha256"]
              and sample["views"]==12 and len(sample["labels"])==4, "Archived worker")
        count += sample["unique_checkpoints"]
        for name,result in sample["labels"].items():
            comparison,arm = name.split("/")
            kind = {"original-filename":"original","derivative-shuffle":"candidate"}[arm]
            pair, = (p for p in verdict["pairs"][comparison] if p["seed"]==seed)
            check(all(abs(v-pair[kind+"_"+k])<1e-10 for k,v in metrics(result,expected).items()),
                  "Archived paired means")
    for cohort,pairs in verdict["pairs"].items():
        values = verdict["aggregates"][cohort]
        check(values["median_psnr_delta"]==median(p["candidate_psnr"]-p["original_psnr"] for p in pairs)
              and values["minimum_ssim_delta"]==min(p["candidate_ssim"]-p["original_ssim"] for p in pairs),
              "Paired summary")
    return dict(size=[256,192], views=12, seeds=[20402,20403,20404], labels_per_seed=4,
                labeled_scores=old["final_score_records"], distinct_per_seed_states_total=count,
                unique_renders_within_seed=12*count, metrics=verdict["aggregates"],
                elapsed_ratio=verdict["replay_median_elapsed_ratio"], elapsed_limit=verdict["replay_elapsed_limit"],
                qualified=verdict["qualified"], report_sha256=old["report_sha256"],
                qualification="Archived Phase 334 selection only. Final reservations remain consumed.")


if __name__=="__main__":
    os.umask(0o077)
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("oracle","companion","final-report","out"):
        parser.add_argument("--"+name,required=True,type=Path)
    parser.add_argument("--scores",required=True,nargs=2,type=Path,help="Original 392 and 393 score reports")
    args=parser.parse_args()
    split=read(DOC/"phase328_kitchen_metadata_split.json",SPLIT)
    dev=read(DOC/"phase330_kitchen_development_readback.json",
             "b4962f93957a4bec3c758a3e83805d7a62846c768de66f9b5f9d92a7776c828d")
    final=read(DOC/"phase333_kitchen_final_localization_readback.json",
               "9b6a48ef142d17a0670589e605c38b18bc18cbd3287fa7faacbabb47e0ef1736")
    check(Counter(v["role"] for v in split["views"])==split["role_counts"]==dict(train=255,dev=12,final=12)
          and dev["source_manifest_sha256"]==final["phase328_manifest_sha256"]==SPLIT
          and dev["reviewed_map_receipt_sha256"]==final["map_receipt_sha256"]
          and all(r["independent_receipt_audit_pass"] and r["accepted_poses"]==12 and r["rejected_poses"]==0
                  for r in (dev,final)), "Split and pose lineage")
    names=sorted(v["name"] for v in split["views"] if v["role"]=="final")
    summary=dict(phase=553,status="PASS",scope="Kitchen historical evaluations only. No Flight holdout evaluation.",
                 source_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),split_sha256=SPLIT,
                 roles=split["role_counts"],image_reads=0,development=development(args,dev),
                 sealed_final=sealed(args.final_report,final,names))
    with args.out.open("x") as f:
        json.dump(summary,f,indent=2,allow_nan=False)
        f.write("\n")
