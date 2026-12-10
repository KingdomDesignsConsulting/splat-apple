"""Independently inspect retained Phase 353 workers, optimizer state and preview."""
import argparse
from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path

from PIL import Image

from audit_phase345_347_process_outputs import (
    check, covered_source, digest, gate, load_training, read, same_arrays,
)

SOURCE_TREE = "ec8f12b3e557e39b8b85040b7810f3016e2f4d48"
DESCRIPTOR = "5dc50b6827fbea825dc6cff9c778f6ba7e483ca6311f6106780c66f9b3a10dcb"
SECTIONS = ((0, 600), (121, 239), (239, 255), (255, 510), (510, 600))
P345 = "ec96225b2c22c04446c34bac7429471da9d67db728aea8bf5fb100fe44e531bf"
CAP_MESSAGE = "Streamed prepared training failed: Resumed run would exceed the 600-step limit"


def audit(args):
    raw, refused = read(args.report), read(args.first_attempt)
    check(refused["phase"] == "353" and refused["status"] == "INCOMPLETE" and
          refused["error"].startswith("GPU_LOCK_BUSY: legacy experiment PID(s)") and
          refused["executed_verified"] == 0 and not refused["workers"] and
          not refused["gpu_gate_attempts"] and refused["peak_admitted_pct"] is None,
          "Initial hold ran a worker or recorded unexpected evidence")
    folder = args.report.with_name(args.report.stem + "_artifacts")
    manifest = read(folder / "manifest.json")
    check(raw["status"] == "PASS" and raw["phase"] == manifest["phase"] == "353" and
          raw["manifest"] == manifest and raw["reused"] == 0 and raw["executed_verified"] == 6 and
          len(raw["workers"]) == len(manifest["jobs"]) == 6, "Incomplete full-budget chain")
    covered_source(manifest, SOURCE_TREE)
    locks = raw["lock_events"]
    check([event["event"] for event in locks] == ["acquired", "owner_closed"] and
          locks[0]["pid"] == locks[1]["pid"], "Report did not retain matching lease events")
    prior_time = datetime.fromisoformat(locks[0]["utc"])
    admissions, pids, summaries, training = [], [], [], []
    spec = read(args.descriptor)
    sampler = spec["sampler_order"]
    identity = "deterministic-sh0-keyfix-v2:" + DESCRIPTOR
    check(digest(args.descriptor) == DESCRIPTOR and len(sampler) == 255 and
          all(view["role"] == "train" for view in spec["views"]), "Unexpected prepared cohort")
    p345_folder = args.phase345.with_name(args.phase345.stem + "_artifacts")
    check(digest(args.phase345) == P345, "Phase 345 report identity differs")
    prior = read(args.phase345)
    earlier = [read(p345_folder / f'{prior["workers"][i]["name"]}.private/receipt.json') for i in (1, 2)]
    for prior_index, receipt in zip((1, 2), earlier, strict=True):
        alias = p345_folder / f'{prior["workers"][prior_index]["name"]}.private'
        bound = prior["workers"][prior_index]["result"]["result"]
        check(digest(alias / "receipt.json") == bound["receipt_sha256"] and
              digest(alias / "model.splat") == receipt["checkpoint_sha256"] == bound["checkpoint_sha256"],
              "Original Phase 345 model or receipt differs")
    check(earlier[0]["start_step"] == 0 and earlier[0]["step"] == earlier[1]["start_step"] == 119 and
          earlier[1]["step"] == 121 and earlier[1]["resume_sha256"] == earlier[0]["checkpoint_sha256"] and
          earlier[0]["view_indices"] + earlier[1]["view_indices"] == sampler[:121], "Actual Phase 345 exposure differs")
    active_parent = earlier[1]["checkpoint_sha256"]

    for index, (worker, job, submitted) in enumerate(zip(
            raw["workers"], manifest["jobs"], raw["matrix"]["rows"], strict=True)):
        name = worker["name"]
        base = folder / name
        report = read(base.with_suffix(".json"))
        marker = read(base.with_suffix(".checkpoint.json"))
        output = base.with_suffix(".private")
        receipt = read(output / "receipt.json")
        result = report["result"]
        check(report == worker["result"] and result == submitted and marker == worker["checkpoint"] and
              marker["manifest"] == manifest and marker["job"] == report["job"] == job and
              marker["report_sha"] == digest(base.with_suffix(".json")) and
              marker["log_sha"] == digest(base.with_suffix(".log")) and
              result["receipt_sha256"] == digest(output / "receipt.json") and
              result["stdout_sha256"] == digest(base.with_suffix(".stdout.json")) and
              result["stderr_sha256"] == digest(base.with_suffix(".stderr.log")) and
              receipt == read(base.with_suffix(".stdout.json")) and result["returncode"] == 0 and
              result["lease_inherited"] and receipt["status"] == "PASS" and report["status"] == "PASS" and
              receipt["identity"] == identity and result["checkpoint_sha256"] == receipt["checkpoint_sha256"],
              "Worker or output hash binding differs")
        admissions.extend(gate(marker))
        begins = datetime.fromisoformat(marker["gate"]["confirmations"][0]["utc"])
        ends = datetime.fromisoformat(marker["completed_utc"])
        check(prior_time < begins < ends and job["gpu_ceiling"] == 15, "Worker gates overlap")
        prior_time = ends
        pids.extend((result["cli_pid"], result["worker_pid"]))
        details = dict(mode=job["mode"], wall_seconds=result["wall_seconds"], rss_bytes=result["rss_bytes"])
        if index < len(SECTIONS):
            before, after = SECTIONS[index]
            model, header, arrays = load_training(output, receipt, identity)
            runtime = header["runtime"]
            check(job["start"] == receipt["start_step"] == before and job["end"] == receipt["step"] == after and
                  receipt["view_indices"] == [sampler[step % 255] for step in range(before, after)] and
                  runtime["sampler_order"] == sampler and runtime["edits"] == receipt["edits"] == after // 120 and
                  (receipt.get("resume_sha256") == active_parent if index else "resume_sha256" not in receipt),
                  "Restored checkpoint chain or sampler differs")
            if index:
                active_parent = receipt["checkpoint_sha256"]
            training.append((model, header, arrays, receipt))
            details.update(start=before, end=after, seconds=receipt["training_seconds"],
                           population=receipt["population"], events=receipt["events"], next_id=runtime["next_id"],
                           loss=receipt["last_loss"], preview_interactions=receipt["preview_interactions"],
                           checkpoint_sha256=receipt["checkpoint_sha256"])
        else:
            png = output / "preview.png"
            with Image.open(png) as picture:
                check(picture.size == (640, 480) and picture.mode == "RGB", "Unexpected decoded preview")
                pixels = sha256(picture.tobytes()).hexdigest()
            endpoint = training[-1][3]
            cap = result["cap_refusal"]
            check(sha256(png.read_bytes()).hexdigest() == receipt["png_sha256"] and
                  receipt["renderer"] == "bounded-sh0-keyfix-v2" and receipt["role"] == "train" and
                  receipt["descriptor_sha256"] == endpoint["preview_descriptor_sha256"] and
                  receipt["frame_sha256"] == endpoint["preview_frame_sha256"] and
                  receipt["render"]["interactions"] == endpoint["preview_interactions"] and
                  receipt["checkpoint_sha256"] == active_parent and receipt["step"] == 600 and
                  cap == dict(exit_code=1, diagnostic=CAP_MESSAGE, output_created=False,
                              input_checkpoint_sha256=active_parent) and not (folder / "rejected-601").exists(),
                  "Preview or step-limit refusal differs")
            details.update(png_sha256=receipt["png_sha256"], decoded_rgb_sha256=pixels,
                           float32_frame_sha256=receipt["frame_sha256"],
                           preview_interactions=receipt["render"]["interactions"], cap_refusal=cap)
        summaries.append(details)
    reference, endpoint = training[0], training[-1]
    events = reference[3]["events"]
    event_steps = [120, 240, 360, 480, 600]
    check(len(set(pids)) == 12 and prior_time <= datetime.fromisoformat(locks[1]["utc"]) and
          raw["peak_admitted_pct"] == max(admissions) <= 15 and
          [event["step"] for event in events] == event_steps and
          earlier[1]["events"] + [event for _, _, _, receipt in training[1:] for event in receipt["events"]] == events and
          earlier[0]["view_indices"] + earlier[1]["view_indices"] +
          [view for _, _, _, receipt in training[1:] for view in receipt["view_indices"]] == reference[3]["view_indices"] and
          reference[0].read_bytes() == endpoint[0].read_bytes() and reference[1] == endpoint[1] and
          same_arrays(reference[2], endpoint[2]) and all(reference[3][key] == endpoint[3][key] for key in
          ("last_loss", "preview_descriptor_sha256", "preview_frame_sha256", "preview_interactions")),
          "Uninterrupted and resumed v2 states or exact view/edit history differ")
    return dict(status="VERIFIED", phase=353, report_sha256=digest(args.report),
                first_attempt_sha256=digest(args.first_attempt), first_attempt_admitted_workers=0,
                source_git_tree=SOURCE_TREE, verified_source_files=len(manifest["scripts"]),
                fresh_cli_children=6, peak_admitted_gpu_pct=max(admissions), gpu_gate_readings=admissions,
                exact_checkpoint=True, exact_tensors=19, exact_exposure_steps=600,
                matching_population_events=events, steps_at_sampler_wraps=[255, 510], rows=summaries,
                endpoint_checkpoint_sha256=active_parent, descriptor_sha256=DESCRIPTOR, dev_reads=0, final_reads=0)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("report", "first-attempt", "phase345", "descriptor", "out"):
        cli.add_argument(f"--{name}", required=True, type=Path)
    args = cli.parse_args()
    evidence = audit(args)
    with args.out.open("x") as stream:
        json.dump(evidence, stream, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
