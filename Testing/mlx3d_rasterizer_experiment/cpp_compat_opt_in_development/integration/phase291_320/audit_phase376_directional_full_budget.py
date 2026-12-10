"""Reopen both full-budget v4 trajectories without importing MLX."""
import argparse
from collections import Counter
from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path
import re

from PIL import Image

from audit_phase345_347_process_outputs import (
    HERE, check, covered_source, digest, gate, load_training, read, same_arrays,
)
from mlx_gs.training.directional_identity import BACKEND, checkpoint_identity

DESCRIPTOR = "64eb50a790001b7ff89a0938ddbe3540e332ec8bd60b341538b8d70c7bb30b49"
INTERVALS = ((0,600),(0,119),(119,239),(239,255),(255,510),(510,600),(600,600))


def audit(path, descriptor, tree, source, expected):
    check(digest(path) == expected and digest(descriptor) == DESCRIPTOR and
          all(re.fullmatch(r"[0-9a-f]{40}", value) for value in (tree,source)),
          "Private report, directional descriptor or published source differs")
    spec = read(descriptor)
    order = spec["sampler_order"]
    check(spec["version"] == 4 and spec["backend"] == BACKEND and spec["size"] == [640,480] and
          len(order) == 255 and sorted(order) == list(range(255)) and
          all(view["role"] == "train" for view in spec["views"]), "Full-budget view set differs")
    identity = checkpoint_identity(DESCRIPTOR)
    path = path.resolve(strict=True)
    directory = path.with_name(path.stem+"_artifacts")
    raw = read(path)
    matrix, manifest, locks = raw["matrix"], raw["manifest"], raw["lock_events"]
    check(raw["phase"] == manifest["phase"] == "376" and raw["status"] == "PASS" and
          raw["executed_verified"] == len(raw["workers"]) == 7 and raw["reused"] == 0 and
          read(directory/"manifest.json") == manifest and read(directory/"wheel_cache_manifest.json") == read(HERE/"wheels.json") and
          [entry["event"] for entry in locks] == ["acquired","owner_closed"] and locks[0]["pid"] == locks[-1]["pid"],
          "Phase 376 lease or matrix differs")
    covered_source(manifest,tree)
    all_rows, samples, pids = [], [], set()
    prior = datetime.fromisoformat(locks[0]["utc"])
    for idx, (entry, job, span) in enumerate(zip(raw["workers"],manifest["jobs"],INTERVALS,strict=True)):
        stem = directory/entry["name"]
        private, worker_path = stem.with_suffix(".private"), stem.with_suffix(".json")
        receipt_file = private/"receipt.json"
        rec, worker, marker = read(receipt_file),read(worker_path),read(stem.with_suffix(".checkpoint.json"))
        result = worker["result"]
        stdout,stderr = stem.with_suffix(".stdout.json"),stem.with_suffix(".stderr.log")
        checks = {"receipt_sha256": digest(receipt_file), "stdout_sha256": digest(stdout), "stderr_sha256": digest(stderr)}
        if idx == 0:
            telemetry_path = stem.with_suffix(".directional-telemetry.json")
            checks["telemetry_sha256"] = digest(telemetry_path)
            check(read(telemetry_path)==result["directional_telemetry"],"Directional telemetry values differ")
        check(tuple(job[k] for k in ("start","end"))==span and job["gpu_ceiling"]==15 and
              job["descriptor_sha256"]==DESCRIPTOR and worker==entry["result"] and marker==entry["checkpoint"] and
              worker["job"]==marker["job"]==job and marker["manifest"]==manifest and
              marker["report_sha"]==digest(worker_path) and marker["log_sha"]==digest(stem.with_suffix(".log")) and
              Path(marker["original"]).resolve()==directory and
              worker["dependency_inventory_sha"]==raw["runtime_dependency_sha256"] and
              result==(matrix["reference"] if idx==0 else matrix["literal"][idx-1]) and
              checks==worker["output_checksums"] and all(result[k]==v for k,v in checks.items()) and
              result["lease_inherited"] and marker["returncode"]==result["returncode"]==0 and
              rec==read(stdout) and rec["identity"]==identity and rec["status"]=="PASS" and
              result["wall_seconds"]>0 and result["rss_bytes"]>0,"Actual worker, console or receipt differs")
        ids={result["worker_pid"],result["cli_pid"]}
        begin=datetime.fromisoformat(marker["gate"]["confirmations"][0]["utc"])
        end=datetime.fromisoformat(marker["completed_utc"])
        check(len(ids)==2 and not pids.intersection(ids) and prior<begin<end,"Admitted process order differs")
        pids.update(ids)
        prior=end
        samples.extend(gate(marker))
        all_rows.append((private,rec,result))
    check(len(pids)==14 and prior<datetime.fromisoformat(locks[1]["utc"]) and
          max(samples)==raw["peak_admitted_pct"] and all(matrix[k]==0 for k in ("source_image_reads","dev_reads","final_reads")),
          "Final provenance or device receipt differs")

    expected_views=[order[i%255] for i in range(600)]
    loaded=[]
    for (folder,rec,result),(start,end) in zip(all_rows[:-1],INTERVALS[:-1],strict=True):
        model,header,arrays=load_training(folder,rec,identity)
        events=rec["events"]
        check((rec["start_step"],rec["step"])==(start,end) and rec["view_indices"]==expected_views[start:end] and
              header["runtime"]["sampler_order"]==order and header["runtime"]["edits"]==end//120 and
              [event["step"] for event in events]==[s for s in range(120,601,120) if start<s<=end] and
              all(event["cloned"]+event["split"]+event["pruned"]>0 and
                  event["after"]==event["before"]+event["cloned"]+event["split"]-event["pruned"] for event in events),
              "Actual exposure or scheduled population events differ")
        loaded.append((model,header,arrays,rec))
    for previous,current in zip(loaded[1:-1],loaded[2:],strict=True):
        check(current[3]["resume_sha256"]==previous[3]["checkpoint_sha256"],"Segment checkpoint parent differs")
    full,restored=loaded[0],loaded[-1]
    check(full[0].read_bytes()==restored[0].read_bytes() and full[1]==restored[1] and
          same_arrays(full[2],restored[2]) and [event for row in loaded[1:] for event in row[3]["events"]]==full[3]["events"] and
          all(full[3][key]==restored[3][key] for key in ("last_loss","preview_frame_sha256","preview_descriptor_sha256")),
          "Reference and exact full-budget restored output differ")
    folder,preview,result=all_rows[-1]
    png=folder/"preview.png"
    with Image.open(png,formats=("PNG",)) as image:
        check(image.mode=="RGB" and image.size==(640,480),"Literal v4 PNG raster differs")
        rgb=sha256(image.tobytes()).hexdigest()
    refusal=result["cap_refusal"]
    check(digest(png)==preview["png_sha256"]==result["png_sha256"] and rgb==result["decoded_rgb_sha256"] and
          preview["role"]=="train" and preview["camera_id"]=="train-0090" and preview["step"]==600 and
          preview["checkpoint_sha256"]==restored[3]["checkpoint_sha256"] and
          preview["frame_sha256"]==restored[3]["preview_frame_sha256"] and
          preview["descriptor_sha256"]==restored[3]["preview_descriptor_sha256"] and
          refusal["exit_code"]==1 and not refusal["output_created"] and not (directory/"rejected-601").exists() and
          refusal["input_checkpoint_sha256"]==restored[3]["checkpoint_sha256"],
          "Literal v4 PNG, checkpoint or real step-cap rejection differs")
    telemetry=all_rows[0][2]["directional_telemetry"]
    active=telemetry["selected_steps"]
    steps=[entry["step"] for entry in active]
    check(steps==sorted(set(steps)) and len(steps)==telemetry["active_updates"] and
          telemetry["ordinary_updates"]==600-len(steps) and
          all(1<=row["step"]<=600 and row["view"]==expected_views[row["step"]-1] and
              0<row["rows"]<=row["interactions"]<=row["tile_visits"]<=2_000_000 for row in active) and
          telemetry["updates_by_view"]==dict(Counter(str(row["view"]) for row in active)) and
          telemetry["first_active_step"]==(steps[0] if steps else None) and
          telemetry["last_active_step"]==(steps[-1] if steps else None) and
          all(telemetry[key]==max((v[field] for v in active),default=0) for key,field in (
              ("peak_selected_rows","rows"),("peak_selected_interactions","interactions"),
              ("peak_directional_tile_visits","tile_visits"))),"Actual directional activation totals differ")
    return dict(status="VERIFIED", phase=376, supervisor_report_sha256=expected, source_git_tree=tree,
                source_github_commit=source, verified_source_files=len(manifest["scripts"]), fresh_native_children=7,
                literal_cli_processes=6, all_admissions_pct=samples, peak_gpu_pct=max(samples),
                checkpoint_sha256=restored[3]["checkpoint_sha256"], tensors=len(restored[2]),
                preview_png_sha256=digest(png), preview_decoded_rgb_sha256=rgb,
                events=full[3]["events"], wrap_steps=[256,511], checkpoint_step=600, refusal=refusal,
                telemetry=telemetry, wall_seconds=[row[2]["wall_seconds"] for row in all_rows],
                rss_bytes=[row[2]["rss_bytes"] for row in all_rows])


if __name__ == "__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("report",type=Path)
    cli.add_argument("descriptor",type=Path)
    cli.add_argument("--source-tree",required=True)
    cli.add_argument("--source-github-commit",required=True)
    cli.add_argument("--report-sha256",required=True)
    args=cli.parse_args()
    print(json.dumps(audit(args.report,args.descriptor,args.source_tree,args.source_github_commit,args.report_sha256),
                     sort_keys=True,separators=(",",":")))
