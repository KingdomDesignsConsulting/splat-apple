"""Reopen both fresh Room v4 trajectories without importing MLX."""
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

DESCRIPTOR = "5fb3d5fe6590a05533ca34b37360b30af90a6a83ab025338a200486955348633"
INTERVALS = ((0, 241), (0, 239), (239, 241), (241, 241))
PRODUCTION_TRAINER = "mlx_gs.prepared_train_streamed"
PRODUCTION_PREVIEW = "mlx_gs.preview_checkpoint"


def audit(path, descriptor, tree, source, expected):
    check(digest(path) == expected and digest(descriptor) == DESCRIPTOR and
          all(re.fullmatch(r"[0-9a-f]{40}", value) for value in (tree,source)),
          "Private report, directional descriptor or published source differs")
    spec = read(descriptor)
    order = spec["sampler_order"]
    check(spec["version"] == 4 and spec["backend"] == BACKEND and spec["size"] == [384,256] and
          len(order) == 251 and order[0] == 138 and sorted(order) == list(range(251)) and
          all(view["role"] == "train" for view in spec["views"]), "Room training view set differs")
    identity = checkpoint_identity(DESCRIPTOR)
    path = path.resolve(strict=True)
    directory = path.with_name(path.stem+"_artifacts")
    raw = read(path)
    matrix, manifest, locks = raw["matrix"], raw["manifest"], raw["lock_events"]
    check(raw["phase"] == manifest["phase"] == "380" and raw["status"] == "PASS" and
          raw["executed_verified"] == len(raw["workers"]) == 4 and raw["reused"] == 0 and
          matrix["endpoint"] == 241 and matrix["train_updates"] == 482 and matrix["exact_recovery"] and
          matrix["tensor_count"] == 19 and matrix["literal_cli_processes"] == 3 and
          read(directory/"manifest.json") == manifest and read(directory/"wheel_cache_manifest.json") == read(HERE/"wheels.json") and
          [entry["event"] for entry in locks] == ["acquired","owner_closed"] and locks[0]["pid"] == locks[-1]["pid"],
          "Phase 380 lease or matrix differs")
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
            check(read(telemetry_path) == result["directional_telemetry"] and
                  result["module"].endswith(".phase380_observe_room"), "Directional observer evidence differs")
        else:
            check(result["module"] == (PRODUCTION_PREVIEW if idx == 3 else PRODUCTION_TRAINER),
                  "Literal module differs")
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
    check(len(pids)==8 and prior<datetime.fromisoformat(locks[1]["utc"]) and
          max(samples)==raw["peak_admitted_pct"] and all(matrix[k]==0 for k in ("source_image_reads","dev_reads","final_reads")),
          "Final provenance or device receipt differs")

    expected_views=[order[i%251] for i in range(241)]
    loaded=[]
    for (folder,rec,result),(start,end) in zip(all_rows[:-1],INTERVALS[:-1],strict=True):
        model,header,arrays=load_training(folder,rec,identity)
        events=rec["events"]
        check((rec["start_step"],rec["step"])==(start,end) and rec["view_indices"]==expected_views[start:end] and
              header["runtime"]["sampler_order"]==order and header["runtime"]["edits"]==end//120 and
              [event["step"] for event in events]==[s for s in (120,240) if start<s<=end] and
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
          "Room reference and restored output differ")
    folder,preview,result=all_rows[-1]
    png=folder/"preview.png"
    with Image.open(png,formats=("PNG",)) as image:
        check(image.mode=="RGB" and image.size==(384,256),"Literal v4 PNG raster differs")
        rgb=sha256(image.tobytes()).hexdigest()
    check(digest(png)==preview["png_sha256"]==result["png_sha256"] and rgb==result["decoded_rgb_sha256"] and
          preview["role"]=="train" and preview["camera_id"]=="train-0138" and preview["step"]==241 and
          preview["version"] == 2 and preview["renderer"] == "bounded-sh0-keyfix-v2" and
          0 < preview["render"]["interactions"] == all_rows[0][2]["preview_interactions"] <= 2_000_000 and
          preview["checkpoint_sha256"]==restored[3]["checkpoint_sha256"] and
          preview["frame_sha256"]==restored[3]["preview_frame_sha256"] and
          preview["descriptor_sha256"]==restored[3]["preview_descriptor_sha256"],"Literal Room v4 PNG or checkpoint differs")
    telemetry=all_rows[0][2]["directional_telemetry"]
    active=telemetry["selected_steps"]
    steps=[entry["step"] for entry in active]
    check(steps==sorted(set(steps)) and len(steps)==telemetry["active_updates"] and
          telemetry["first_selected_rows"]==[298,2209] and steps[:1]==[1] and active[0]["view"]==138 and active[0]["rows"]==2 and
          active[0]["interactions"]==32 and telemetry["ordinary_updates"]==241-len(steps) and
          all(1<=row["step"]<=241 and row["view"]==expected_views[row["step"]-1] and
              0<row["rows"]<=row["interactions"]<=row["tile_visits"]<=2_000_000 for row in active) and
          telemetry["updates_by_view"]==dict(Counter(str(row["view"]) for row in active)) and
          telemetry["first_active_step"]==(steps[0] if steps else None) and
          telemetry["last_active_step"]==(steps[-1] if steps else None) and
          all(telemetry[key]==max((v[field] for v in active),default=0) for key,field in (
              ("peak_selected_rows","rows"),("peak_selected_interactions","interactions"),
              ("peak_directional_tile_visits","tile_visits"))),"Actual directional activation totals differ")
    return dict(status="VERIFIED", phase=380, supervisor_report_sha256=expected, source_git_tree=tree,
                source_github_commit=source, verified_source_files=len(manifest["scripts"]), fresh_native_children=4,
                literal_cli_processes=3, all_admissions_pct=samples, peak_gpu_pct=max(samples),
                checkpoint_sha256=restored[3]["checkpoint_sha256"], tensors=len(restored[2]),
                preview_png_sha256=digest(png), preview_decoded_rgb_sha256=rgb,
                internal_frame_sha256=preview["frame_sha256"], preview_interactions=preview["render"]["interactions"],
                lease_seconds=(datetime.fromisoformat(locks[1]["utc"]) - datetime.fromisoformat(locks[0]["utc"])).total_seconds(),
                events=full[3]["events"], checkpoint_step=241,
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
