"""Reconstruct warm-window changes directly from authenticated installed renderer readings."""

import argparse
import os
from pathlib import Path
from statistics import median, quantiles
import sys

import run_phase437_renderer_series as series
from qualification_common import HERE, digest, write_report
from run_phase297_replay import check

METRICS = ("p50_ms", "p95_ms", "median_active", "median_cache", "median_live_cache", "peak_live_cache")


def window(rows):
    times = [row["seconds"]*1000 for row in rows]
    return dict(samples=len(rows), p50_ms=median(times), p95_ms=quantiles(times, n=20, method="inclusive")[-1],
                median_active=median(row["memory"]["active_bytes"] for row in rows),
                median_cache=median(row["memory"]["cache_bytes"] for row in rows),
                median_live_cache=median(map(series.prior.live, rows)), peak_live_cache=max(map(series.prior.live, rows)))


def analyze(stage, data):
    readings = data["readings"]
    count = 4 if stage == "437" else 8
    cases = []
    for case in range(count):
        selected = [row for row in readings if row["case"] == case]
        n = len(selected)
        check(n == series.FRAMES // count and [r["cycle"] for r in selected] == list(range(n)),
              "Case count or repeat order changed")
        windows = [window(selected[max(1, start):start+128]) for start in range(0, n, 128)]
        trend = {}
        for metric in METRICS:
            values = [item[metric] for item in windows]
            slopes = [(values[j]-values[i])/(j-i) for i in range(len(values)) for j in range(i+1, len(values))]
            trend[metric] = dict(late_minus_early=values[-1]-values[0], median_slope_per_window=median(slopes),
                                 late_over_early=values[-1]/values[0] if values[0] else None,
                                 strictly_increasing=all(a < b for a, b in zip(values, values[1:])))
        cases.append(dict(slot=case, original_case=(0, 1, 6, 7)[case] if count==4 else case,
                          cold=selected[0]["seconds"]*1000, windows=windows, trends=trend))
    return dict(cases=cases, peaks=max(map(series.prior.live, readings)),
                min_free_pct=min(h["free_memory_pct"] for h in data["hosts"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--control", nargs=2, action="append", metavar=("SHA256", "REPORT"), required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    check(len(args.control) == 4 and not os.path.lexists(args.out), "Expected four controls and fresh report")
    with series.control.environment() as root:
        controls = series.control.controls(root)
        hashes, records = series.chain(controls, args.control)
        check("mlx.core" not in sys.modules and list(records) == list(series.STAGES), "Missing certified schedules")
        results = {stage: analyze(stage, data) for stage, data in records.items()}
        write_report(args.out, dict(status="PASS", phase="440", prior_sha256=hashes, diagnostics=results,
                     case_identities=controls[0]["all_cases"], interpretation="descriptive only",
                     source_sha256={key: digest(HERE / key) for key in (*series.SOURCES, Path(__file__).name)},
                     source_image_reads=0, packed_target_reads=0, dev_reads=0, final_reads=0))


if __name__ == "__main__":
    main()
