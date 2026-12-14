"""CPU-only common-budget and sensitivity diagnostics on exact, archived score identities."""

import argparse
import os
from pathlib import Path
from statistics import mean, median

import run_phase427_paired_quality as paired
from qualification_common import digest, write_report
from run_phase297_replay import check

FRACTIONS = (0.25, 0.5, 0.75, 1.0)
GAINS = (2.5103, 3.0103, 3.5103)


def common_grid(arms, means):
    rows = []
    for i in range(0, 6, 2):
        lanes = {a["route"]: a["observations"] for a in arms[i:i+2]}
        end = min(lane[-1]["observed_seconds"] for lane in lanes.values())
        for fraction in FRACTIONS:
            budget = end * fraction
            selected = {}
            for route, lane in lanes.items():
                match = next((row for row in reversed(lane) if row["observed_seconds"] <= budget), None)
                selected[route] = dict(**match, **means[match["score_id"]]) if match is not None else None
            delta = None
            if all(selected.values()):
                delta = {key: selected["fixed"][key] - selected["compact"][key] for key in ("step", "psnr", "ssim")}
            rows.append(dict(pair=i//2+1, budget_seconds=budget, fraction=fraction,
                             latest=selected, fixed_minus_compact=delta))
    return rows


def sensitivity(arms, oracle):
    proof, scores = oracle[:2]
    rows = []
    for omitted in [None, *paired.reference.scorer.VIEW_IDS]:
        metrics = []
        for key in proof["identities"]:
            view_rows = [row for row in scores[key]["per_view"] if row["view"] != omitted]
            check(len(view_rows) == 12-int(omitted is not None), "Unexpected development subset")
            metrics.append({k: mean(row[k] for row in view_rows) for k in ("psnr", "ssim")})
        for gain in GAINS:
            target = dict(psnr=metrics[0]["psnr"] + gain, ssim=metrics[0]["ssim"])
            index = next((i for i, row in enumerate(metrics) if all(row[k] >= target[k] for k in target)), None)
            times, ratios = [], []
            if index is not None:
                for i in range(0, 6, 2):
                    sample = {arm["route"]: arm["observations"][index]["observed_seconds"] for arm in arms[i:i+2]}
                    times.append(sample)
                    ratios.append(sample["fixed"]/sample["compact"])
            rows.append(dict(omitted=omitted, gain_db=gain, threshold=target, right_censored=index is None,
                             crossing_step=None if index is None else 60*index, crossing_seconds=times,
                             paired_ratios=ratios, median_ratio=median(ratios) if ratios else None))
    return rows


def analyze(seed, series, receipts, phase):
    check(len(receipts) == 3, "All three complete pairs required for each seed")
    oracle = paired.approved(seed)
    hashes, arms = paired.history(seed, series, receipts, oracle)
    decision = paired.quality(arms, oracle[0]["means"])
    data = dict(primary=decision, seed=seed, pairs_sha256=hashes, oracle_sha256=paired.ORACLES[seed])
    if phase == 429:
        rows = common_grid(arms, oracle[0]["means"])
        for end, pair in zip(rows[3::4], decision["pairs"], strict=True):
            check(end["budget_seconds"] == pair["common_budget_seconds"] and
                  end["latest"] == pair["common_budget_observations"], "Primary common budget differs")
        return dict(data, budgets=rows)
    rows = sensitivity(arms, oracle)
    check(rows[1]["crossing_step"] == 240 and rows[1]["threshold"] == decision["threshold"] and
          rows[1]["median_ratio"] == decision["median_paired_ratio"], "Sensitivity anchor differs")
    return dict(data, sensitivity=rows)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--phase", type=int, choices=(429, 430), required=True)
    cli.add_argument("--series", required=True)
    cli.add_argument("--first", nargs=2, action="append", metavar=("SHA256", "REPORT"), required=True)
    cli.add_argument("--second", nargs=2, action="append", metavar=("SHA256", "REPORT"), required=True)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    check(not os.path.lexists(args.out), "Fresh output required")
    results = [analyze(20402, args.series, args.first, args.phase),
               analyze(20403, args.series, args.second, args.phase)]
    write_report(args.out, dict(phase=args.phase, status="PASS", scope="diagnostic arithmetic only",
                                results=results, image_reads=0, source_sha256=digest(Path(__file__))))


if __name__ == "__main__":
    main()
