"""Report matched endpoint quality and sampled quality at comparable time."""
import argparse
import json
from pathlib import Path

THRESHOLDS = {"fern": 21.571, "bonsai": 12.938}


def pairs(report):
    groups = {}
    for row in report["matrix"]:
        job = row["job"]
        group = groups.setdefault((job["workload"], job["block"]), {})
        if job["mode"] in group:
            raise ValueError("Repeated mode in comparison block")
        group[job["mode"]] = row["result"]
    return groups


def compare(report):
    output = []
    for (scene, block), group in sorted(pairs(report).items()):
        baseline, variant = group["sh0"], group["sh1"]
        for key in ("identity", "initial_rgb_sha"):
            if baseline[key] != variant[key]:
                raise ValueError(f"{key} differs in {scene} block {block}")
        threshold = THRESHOLDS[scene]
        # Retain the latest observed evaluation within the earlier endpoint.
        equal_time = min(row["curve"][-1]["observed_ms"] for row in group.values())
        modes = {}
        for name, row in group.items():
            trace = row["curve"]
            crossing = next((item for item in trace if item["held"]["psnr"] >= threshold), None)
            sampled = [item for item in trace if item["observed_ms"] <= equal_time]
            modes[name] = dict(initial=row["initial"], final=row["final"],
                elapsed_ms=row["elapsed_ms"], warm_ms=row["warm_ms"], peak_bytes=row["peak"],
                population=row["population"], edits=len(row["events"]),
                first_observed_threshold=crossing, equal_time_observation=sampled[-1] if sampled else None)
        output.append(dict(scene=scene, block=block, threshold_psnr=threshold,
            equal_time_limit_ms=equal_time, modes=modes,
            sh1_delta_psnr=variant["final"]["psnr"]-baseline["final"]["psnr"],
            sh1_delta_ssim=variant["final"]["ssim"]-baseline["final"]["ssim"],
            sh1_elapsed_delta_pct=100*(variant["elapsed_ms"]/baseline["elapsed_ms"]-1)))
    return output


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("audit", type=Path)
    args = cli.parse_args()
    print(json.dumps(compare(json.loads(args.audit.read_text())), indent=2))
