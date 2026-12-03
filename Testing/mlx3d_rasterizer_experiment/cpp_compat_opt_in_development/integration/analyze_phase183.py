"""Verify raw Phase 183 checkpoints and render the lifecycle decision."""
import argparse
import json
from pathlib import Path
from statistics import median

from qualification_common import HERE, digest, invariants, write_report
from run_phase140_143 import label
from run_phase181_matched_capacity import verify
from run_phase183_preflight_lifecycle import CHECKPOINTS, DEPENDENCIES, LABELS, MODES, PREFLIGHT_SHA, jobs, summarize


def read(path):
    return json.loads(path.read_text())


def audit(path):
    report = read(path)
    artifacts = path.with_name(path.stem + "_artifacts")
    manifest = read(artifacts / "manifest.json")
    if (report["phase"] != "183" or report["status"] != "PASS"
            or manifest != report["manifest"] or manifest["jobs"] != jobs("183")
            or manifest["invariants"] != invariants()):
        raise ValueError("Phase 183 input or completeness mismatch")
    for script, expected in manifest["scripts"].items():
        if digest(HERE / script) != expected:
            raise ValueError(f"Script identity differs for {script}")
    checked = []
    for job in jobs("183"):
        key = label(job)
        record = verify(artifacts, key, job, manifest)
        if record is None:
            raise ValueError(f"Missing checkpoint {key}")
        checkpoint, row = record
        if row["dependency_inventory_sha"] != DEPENDENCIES or row["invariants"] != manifest["invariants"]:
            raise ValueError(f"Renderer or dependency identity differs for {key}")
        checked.append(dict(checkpoint=checkpoint, result=row))
    matrix = summarize(checked, "183")
    if matrix != report["matrix"]:
        raise ValueError("Independent summary differs from the archived parent output")
    return dict(
        status="PASS", blocks=matrix, rgb_pairs=len(LABELS)*4*2,
        executed=report["executed_verified"], reused=report["reused"],
        max_admission_pct=max(r["utilization_pct"] for w in checked
                              for r in w["checkpoint"]["gate"]["confirmations"]),
        min_admission_free_pct=min(w["checkpoint"]["free_memory_pct"] for w in checked),
        min_in_worker_free_pct=min(n for w in checked for n in w["result"]["system_free_pct"].values()),
        raw_sha256=digest(path), dependency_sha256=DEPENDENCIES, preflight_sha256=PREFLIGHT_SHA,
    )


def stats(values, unit=""):
    return f"{median(values):+.1f}{unit} ({min(values):+.1f} to {max(values):+.1f}{unit}), {sum(v<0 for v in values)}/4"


def markdown(data, raw_path):
    blocks = data["blocks"]
    output = [
        "# Phase 183 preflight extended lifecycle", "",
        "Four seed blocks followed the Phase 182 moderate-to-dense QHD transition through "
        "100 uninterrupted dense frames in each of three fresh process modes. Scene replacement used "
        "the normal API. Workers retained their allocator cache and began with the same native "
        "reserve in each block. The fixed camera kept the projected workload constant while we "
        "measured cumulative performance. Camera-motion replay belongs to the reconstructed-scene qualification.",
        "", "The frozen original release `0063302` and Phase 155 `c9e7c1a` each issued two first-frame radix sorts. "
        "The exact Phase 182 candidate issued one, with matching projected counts and final slots. "
        f"All {data['rgb_pairs']} candidate-to-control RGB comparisons matched bitwise.",
        "", "## Paired cumulative performance", "",
        "Candidate minus baseline in milliseconds. Negative values favor preflight. Each cell gives "
        "the median, full four-block range, and number of favorable blocks.",
        "", "| Frame | Render vs Phase 155 | Render vs release | Elapsed vs Phase 155 | Elapsed vs release |",
        "|---:|---:|---:|---:|---:|",
    ]
    modes = ("phase155","release")
    for i in CHECKPOINTS:
        paired = [stats([b["paired"][ref][key][str(i)] for b in blocks])
                  for key in ("render_ms","elapsed_ms") for ref in modes]
        output.append(f"| {i} | " + " | ".join(paired) + " |")
    output += ["", "With scene setup, initialization, all five predecessor renders and scene update "
               "included, paired render totals at 100 frames were " +
               " and ".join(f"{stats([b['paired'][ref]['with_setup_ms']['100'] for b in blocks], ' ms')} versus {ref}"
                            for ref in modes) + ".", "",
               "| Seed | Phase 155 cumulative crossings | Release cumulative crossings |",
               "|---:|---|---|"]
    for block in blocks:
        transitions = []
        for ref in modes:
            changes = block["paired"][ref]["crossover"]
            transitions.append(", ".join(str(x["frame"]) +
                               (" (lead)" if x["favorable"] else " (no lead)") for x in changes)
                               or "No crossover")
        output.append(f"| {block['seed']} | {' | '.join(transitions)} |")
    output += ["", "Render totals sum each block's actual per-frame completion times. "
               "Elapsed totals use the same monotonic clock across the uninterrupted sequence and include "
               "trace bookkeeping, checksum verification, allocator observations, and the in-loop "
               "memory-pressure probes. Per-frame render timing starts immediately before "
               "render API invocation and ends after MLX evaluation of RGB.", "",
               "## Absolute measurements", "",
               "| Mode | First ms | Warm median ms | Warm p95 ms | Early warm median ms | Late warm median ms | "
               "Initialization ms | Update ms | Peak MLX GiB | Cache at transition GiB | Final live GiB | Final cache GiB | Final peak RSS GiB |",
               "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for mode in MODES:
        absolute = [b["absolute"][mode] for b in blocks]
        clocks = [median(r[k] for r in absolute) for k in ("first_ms","warm_median_ms","warm_p95_ms",
                  "first_ten_warm_ms","last_ten_ms","init_ms","update_ms")]
        mem = [median(r["peak"] for r in absolute)/2**30,
               median(r["transition_memory"]["cache"] for r in absolute)/2**30]
        mem.extend(median(r["final_memory"][k] for r in absolute)/2**30 for k in ("active","cache","rss"))
        output.append(f"| {mode} | " + " | ".join(f"{v:.3f}" for v in clocks+mem) + " |")
    planning = [b["absolute"]["preflight"]["preflight"]["ms"] for b in blocks]
    phase155_end = [b["paired"]["phase155"]["render_ms"]["100"] for b in blocks]
    release_end = [b["paired"]["release"]["render_ms"]["100"] for b in blocks]
    output += ["", f"Exact preflight cost was {median(planning):.3f} ms median "
               f"({min(planning):.3f} to {max(planning):.3f} ms), including materialization "
               "of the geometry required for the projected count.", "", "## Decision", ""]
    if all(value>0 for value in phase155_end):
        output += ["Keep the first-frame benefit scoped to short or transition-heavy workloads. "
                   "All four 100-frame synchronized render totals favored Phase 155. "
                   "Sequence elapsed time including verification overhead was mixed. The timing bands and observed "
                   "crossings are specific to this synthetic M4 QHD fixture and its allocator history. "
                   "Phase 184 tests whether count reduction or synchronization contributes to the "
                   "warmed penalty at identical native dispatch and capacity.", ""]
    output += [f"At 100 frames, paired render delta versus the frozen release was {stats(release_end, ' ms')}. "
               "The corresponding Phase 155 result determines whether the experiment improves on the "
               "current opt-in recommendation.", ""]
    output += ["", f"The audit verified {data['executed']} new and {data['reused']} reused complete "
               f"workers. Maximum admitted GPU use was {data['max_admission_pct']}%. Free memory stayed "
               f"at or above {data['min_admission_free_pct']}% at admission and "
               f"{data['min_in_worker_free_pct']}% at in-worker checks. Every worker had two consecutive "
               "admission readings at or below 35%, at least two seconds apart.", "",
               f"Raw report SHA-256 `{data['raw_sha256']}`. Pinned worker dependency digest "
               f"`{data['dependency_sha256']}`. Exact Phase 182 candidate SHA-256 "
               f"`{data['preflight_sha256']}`.", "",
               "## Reproduction", "",
               "```sh",
               "B=Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration",
               'conda run --no-capture-output -n splat_apple python "$B/run_phase183_preflight_lifecycle.py" --attest-m4 --out phase183_lifecycle_NEW.json',
               'python3 "$B/analyze_phase183.py" --raw phase183_lifecycle_NEW.json --audit phase183_audit_NEW.json',
               "```", "",
               f"[Verified audit](qualification_evidence/phase183/{raw_path.stem}_audit.json).",
               ""]
    return "\n".join(output)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--raw", type=Path, required=True)
    ap.add_argument("--audit", type=Path, required=True)
    ap.add_argument("--markdown", type=Path)
    args = ap.parse_args()
    data = audit(args.raw)
    write_report(args.audit, data)
    if args.markdown:
        with args.markdown.open("x") as handle:
            handle.write(markdown(data, args.raw))
    print("PHASE 183 AUDIT PASS", len(data["blocks"]), data["rgb_pairs"])
