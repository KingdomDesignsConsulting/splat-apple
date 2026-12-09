"""Verify Phase 323 worker receipts and retained checkpoint lineage on CPU."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
from statistics import mean, median, quantiles

import numpy as np

docs = Path(__file__).resolve().parent
sys.path.insert(0, str(docs))
sys.path.insert(1, str(docs.parents[4] / "mlx_gs" / "training"))
import practical_checkpoint as codec
from audit_phase321_322_physical import admitted, check, digest, read, resources

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("report", type=Path)
path = parser.parse_args().report
raw = read(path)
directory = path.with_name(path.stem + "_artifacts")
manifest = raw["manifest"]
check(raw["phase"] == "323" and manifest == read(directory / "manifest.json"),
      "Wrong phase or manifest")
check(raw["status"] == "PASS" and raw["executed_verified"] == 3 and raw["reused"] == 0,
      "Incomplete physical matrix")
for name, sha in manifest["scripts"].items():
    check(digest(docs.parent / name) == sha, f"Source mismatch: {name}")
check(read(directory / "wheel_cache_manifest.json") == read(docs / "wheels.json"), "Wheels differ")
protocol = read(docs / "bonsai_protocol.json")
train = sorted(r["name"] for r in protocol["views"] if r["role"] == "train")
develop = sorted(r["name"] for r in protocol["views"] if r["role"] == "dev")
views = {step: train[(step - 1) % len(train)] for step in range(601, 726)}
seed_rows = []

for i, parent in enumerate(raw["workers"]):
    name = parent["name"]
    worker = directory / (name + ".json")
    marker = worker.with_suffix(".checkpoint.json")
    log = worker.with_suffix(".log")
    w, m = read(worker), read(marker)
    j = w["job"]
    check(w == parent["result"] and m == parent["checkpoint"] and
          m["job"] == manifest["jobs"][i] == j and m["manifest"] == manifest and
          m["returncode"] == 0 and j["seed"] == i + 20402, "Worker identity mismatch")
    check(digest(worker) == m["report_sha"] and digest(log) == m["log_sha"], "Worker digest mismatch")
    check(w["dependency_inventory_sha"] == raw["runtime_dependency_sha256"], "Dependencies differ")
    result = w["result"]
    p = json.dumps(result, sort_keys=True, allow_nan=False).encode()
    check(hashlib.sha256(p).hexdigest() == w["output_checksums"]["metrics"], "Metrics differ")
    prior = path.parent / "phase295-20261208-215834_artifacts" / f"real_bonsai_4096x256x192_{i}_dynamic-frozen.endpoint.json"
    identity = read(prior)["identity"]
    arms = {}
    for arm, a in result["arms"].items():
        b = worker.with_suffix(f".{arm}.step719.private.splat")
        e = worker.with_suffix(f".{arm}.step725.private.splat")
        check(digest(b) == a["checkpoint_before_sha256"] == w["output_checksums"][f"{arm}_before"] and
              digest(e) == a["checkpoint_after_sha256"] == w["output_checksums"][f"{arm}_after"],
              "Arm private checkpoint hashes differ")
        begin, start = codec.load(b, identity)
        end, stop = codec.load(e, identity)
        check((begin["steps"], end["steps"]) == (719, 725), "Checkpoint ticks differ")
        prefix = a["prefix"]
        pairs = a["continuation"]
        check(len(prefix) == 119 and len(pairs) == 6 and a["initial_restore_exact"], "Cohort coverage differs")
        for step, r in zip(range(601, 720), prefix, strict=True):
            check(r["step"] == step and r["view"] == views[step] and r["seconds"] > 0,
                  "Live prefix view, step or duration differs")
        for step, pair in zip(range(720, 726), pairs, strict=True):
            check(pair["step"] == step and all(pair[k]["view"] == views[step] for k in ("live", "restored")),
                  "Continuation cohort differs")
        times = [r["seconds"] for r in prefix[5:]]
        check(len(times) == a["sustained_steps"] == 114 and median(times) == a["median_seconds"] and
              quantiles(times, n=20, method="inclusive")[-1] == a["p95_seconds"], "Timing reductions differ")
        live_event = pairs[0]["events_live"]
        check(a["scheduled_edit"] == (len(live_event) == 1 and live_event[0]["outcome"] is not None),
              "Expected edit does not match")
        if a["scheduled_edit"]:
            event, = live_event
            selected = [*event["split"], *event["prune"]]
            surviving = ~np.isin(start["ids"], selected)
            expected_parent_ids = [*event["clone"], *np.repeat(event["split"], 2).tolist()]
            expected_child_ids = list(range(begin["runtime"]["next_id"],
                                            begin["runtime"]["next_id"] + len(expected_parent_ids)))
            check(expected_parent_ids == event["parents"] and expected_child_ids == event["children"],
                  "Logical lineage does not match stable IDs")
            check(np.array_equal(stop["ids"], np.r_[start["ids"][surviving], expected_child_ids]) and
                  np.array_equal(stop["parents"], np.r_[start["parents"][surviving], expected_parent_ids]),
                  "Recorded endpoint lineage differs from rederived lineage")
            event_summary = {k:len(event[k]) for k in ("clone", "split", "prune", "children")}
        else:
            event_summary = None
        topology = a["scheduled_edit"] and all(
            event["lineage_exact"] and event["next_id_exact"] and event["reset_exact"] and
            all(event["moments_exact"].values())
            for branch in ("events_live","events_restored") for event in pairs[0][branch]
        )
        check(a["edit_integrity"] == topology, "Edit integrity adjudication differs")
        for pair in pairs:
            comparison = pair["comparison"]
            check(comparison["close"] == (comparison["discrete_exact"] and
                  not any(x["violations"] for x in comparison["deltas"].values())),
                  "Continuation state verdict differs")
        passed = (topology and pairs[0]["rgb_exact"] and
                  pairs[0]["events_live"] == pairs[0]["events_restored"] and
                  all(not p["events_live"] and not p["events_restored"] for p in pairs[1:]) and
                  all(p["comparison"]["close"] for p in pairs))
        check(a["contract_pass"] == passed, "Arm qualification differs")
        evaluation = a["development"]
        rows = evaluation["views"]
        check([r["view"] for r in rows] == develop and all(
                  abs(mean(r[k] for r in rows) - evaluation[k]) <= 1e-10 for k in ("psnr", "ssim")),
              "Development itinerary or metric differs")
        arm_resources = resources(a["resources"], [
            *(r["memory"] for r in prefix), *(p[branch]["memory"] for p in pairs for branch in ("live", "restored"))
        ])
        arms[arm] = dict(
            qualified=passed, edit_integrity=topology, edit=event_summary, median_seconds=median(times),
            p95_seconds=a["p95_seconds"], development_psnr=evaluation["psnr"], development_ssim=evaluation["ssim"],
            resources=arm_resources, prefix_population=prefix[0]["population"],
            final_population=end["population"], checkpoint_719_sha256=digest(b), checkpoint_725_sha256=digest(e),
            first_failed_step=next((p["step"] for p in pairs if not p["comparison"]["close"]), None),
            every_rgb_exact=all(p["rgb_exact"] for p in pairs),
            maximum_observed_state_difference=max((x["max_abs"] for p in pairs
                                                  for x in p["comparison"]["deltas"].values()), default=0.0),
        )
    timing_ratio = arms["candidate"]["median_seconds"] / arms["control"]["median_seconds"]
    check(timing_ratio == result["timing_ratio"], "Sustained timing ratio differs")
    seed_rows.append(dict(seed=j["seed"], roles=j["arm_order"], arms=arms, timing_ratio=timing_ratio,
                          worker_sha256=digest(worker), marker_sha256=digest(marker), log_sha256=digest(log),
                          admitted_gpu_pct=admitted(m), admitted_free_pct=m["free_memory_pct"]))

mat = [dict(seed=r["seed"], candidate=r["arms"]["candidate"]["qualified"],
            control=r["arms"]["control"]["qualified"], timing_ratio=r["timing_ratio"],
            psnr_delta=r["arms"]["candidate"]["development_psnr"]-r["arms"]["control"]["development_psnr"])
       for r in seed_rows]
expected = dict(candidates_pass=all(r["candidate"] for r in mat),
                controls_pass=all(r["control"] for r in mat), seeds=mat)
check(expected == raw["matrix"], "Supervisor decisions differ")
print(json.dumps(dict(phase="323", report_sha256=digest(path), manifest_sha256=digest(directory / "manifest.json"),
                      workers=seed_rows, matrix=expected, source_sha256=manifest["scripts"]),
                 indent=2, allow_nan=False))
