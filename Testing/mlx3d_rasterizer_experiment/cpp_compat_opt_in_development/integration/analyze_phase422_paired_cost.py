"""Read-only post hoc diagnostics for the closed Kitchen two-bank cost decision."""

import argparse
import os
from pathlib import Path
from statistics import median
import sys
from unittest.mock import patch

import run_phase420_two_bank as paired
from qualification_common import HERE, digest, write_report
from run_phase297_replay import check

CONTROLS = {
    "401": ("phase401-kitchen-20261211-225238.json", "8acf1ed239cb376ca07d32ae3e9dcd8a5cc3d9afc9b5fb5797742ae717b8412f"),
    "421": ("phase421-two-bank-20261214-092220.json", "4b25628487e116ae0cae6ae6399f2982eacdbf058ca911754e8f542cd2c9bf54"),
}
CONTRACT = "phase291_320/PHASE422_PAIRED_COST_DIAGNOSTIC_CONTRACT.md"
SOURCES = (*paired.sources("421"), Path(__file__).name, CONTRACT)
LIMIT = .98


def bind(stage):
    root = Path(os.environ["PHASE384_P383_REPORT"]).resolve(strict=True).parent
    name, sha = CONTROLS[stage]
    with patch.dict(os.environ, PHASE422_CONTROL=str(root / name)):
        report, folder = paired.recovery.archived_supervisor("PHASE422_CONTROL", sha, stage, 1)
    if stage == "421":
        job, = paired.jobs(stage)
    else:
        job, = report["manifest"]["jobs"]
        check(job["scene"] == "kitchen" and job["workload"] == paired.engine.WORKLOAD and
              job["tile_source_sha256"] == paired.banks.CONTROL, "Phase 401 comparison differs")
    row, = paired.recovery.authenticated_workers(report, folder, lambda candidate: candidate == job)
    result = row["result"]["result"]
    check(report["manifest"]["jobs"] == [job] and report["matrix"] == result and
          result["exact_gate"] and result["opportunity_gate"] and result["ratio_limit"] == LIMIT and
          result["cost_gate"] == (stage == "401") and
          result["disposition"] == ("PASS" if stage == "401" else "COST_FAIL") and
          report["lock_events"][-1]["event"] == "owner_closed" and
          all(digest(HERE / key) == value for key, value in report["manifest"]["scripts"].items()),
          "Historical gate, lease or source mismatch")
    if stage == "421":
        check(paired.summarize([row], [job]) == result, "Phase 421 matrix mismatch")
    return job, result, row["checkpoint"]["report_sha"]


def diagnostic(case, index):
    timing = case["timing"]
    measured = timing["measured_pairs"]
    check(case["case"] == ("active", "ordinary")[index] and case["exact"] and timing["exact"] and
          len(timing["warm_pairs"]) == 2 and len(measured) == 12, "Unexpected coverage")
    ratios = []
    groups = {"baseline": [], "candidate": []}
    for i, pair in enumerate(measured):
        order = ("baseline", "candidate") if (i+index) % 2 == 0 else ("candidate", "baseline")
        check(pair["pair"] == i+1 and tuple(pair["order"]) == order, "Pair sequence differs")
        samples = pair["observations"]
        check(all(samples[k]["exact"] and type(samples[k]["elapsed_ns"]) is int and
                  samples[k]["elapsed_ns"] > 0 for k in order), "Unauthenticated duration")
        ratio = samples["candidate"]["elapsed_ns"]/samples["baseline"]["elapsed_ns"]
        ratios.append(ratio)
        groups[order[0]].append(ratio)
    check(ratios == timing["paired_ratios"] and median(ratios) == timing["median_paired_ratio"] and
          timing["cost_gate"] == (median(ratios) <= LIMIT) and all(len(group) == 6 for group in groups.values()),
          "Historical ratio or strata mismatch")
    dropped = [median(ratios[:i]+ratios[i+1:]) for i in range(12)]
    return dict(case=case["case"], camera=case["camera"], paired_median=median(ratios),
                order_medians_first={key: median(group) for key, group in groups.items()},
                pairs_at_limit_or_faster=sum(value <= LIMIT for value in ratios), pairs=len(ratios),
                leave_one_out_medians=dropped, leave_one_out_range=[min(dropped), max(dropped)],
                historical_gate=timing["cost_gate"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    check(not os.path.lexists(args.out), "Fresh diagnostic report required")
    old, current = bind("401"), bind("421")
    check(all(old[0][k] == current[0][k] for k in ("slots", "cameras", "descriptor_sha256", "prepared_sha256")) and
          all(a["signatures"] == b["signatures"] and a["camera"] == b["camera"] and
              a["checkpoint_sha256"] == b["checkpoint_sha256"]
              for a, b in zip(old[1]["cases"], current[1]["cases"], strict=True)),
          "Kitchen output or checkpoint comparability differs")
    diagnostics = {}
    for stage, (_, result, worker_sha) in zip(CONTROLS, (old, current), strict=True):
        rows = [diagnostic(case, index) for index, case in enumerate(result["cases"])]
        check(len(rows) == 2 and result["cost_gate"] == all(r["historical_gate"] for r in rows),
              "Campaign aggregate differs from original")
        diagnostics[stage] = dict(report_sha256=CONTROLS[stage][1], worker_sha256=worker_sha, cases=rows,
                                  disposition=result["disposition"])
    check("mlx.core" not in sys.modules, "Native MLX imported")
    write_report(args.out, dict(phase="422", status="PASS", analysis="post-hoc-descriptive", limit=LIMIT,
                prior_decision="COST_FAIL", room_authorized=False, cases_by_phase=diagnostics, image_reads=0,
                source_sha256={key: digest(HERE / key) for key in SOURCES}))


if __name__ == "__main__":
    main()
