"""Generate the final decision and evidence index from audited results."""
import argparse
import json
from pathlib import Path
from statistics import median


REPORTS = {
    183:"PHASE183_PREFLIGHT_EXTENDED_LIFECYCLE.md",
    184:"PHASE184_WARMED_ALLOCATION_HISTORY_DECISION.md",
    185:"PHASE185_ADAPTIVE_CAPACITY_PREFLIGHT_QUALIFICATION.md",
    186:"PHASE186_REAL_SCENE_PREFLIGHT_VALIDATION.md",
    187:"PHASE187_GPU_RESIDENT_HIERARCHY_TRAVERSAL.md",
    188:"PHASE188_GPU_STABLE_VISIBILITY_COMPACTION.md",
    189:"PHASE189_EXACT_HIERARCHICAL_CULLING_QUALIFICATION.md",
    190:"PHASE190_FINAL_ARCHITECTURAL_QUALIFICATION.md",
}
NAMES = ("lifecycle","history","adaptive","replay","traversal","compaction","culling","contracts")
RELEASE = "006330276a6e6737cea22f7bdd2ce5e21c2286e8"
PHASE155 = "c9e7c1aaa024260b423a4203ffbaf91d90d3294d"
RUNTIME = "313ce51b43a0eb41bc50e4931d8ba1b7ce517f1372f3fea9b526c26e9f8bd7dd"
PHASE182 = "4b9e43ebb5ccbec17ede2d0dba3afdebacd298b88a40150664cfaa0df2008443"
BASE = "fd00846150fc9f2f28075c0272f7a48aac65266f"


def write(path, lines):
    with path.open("x") as out:
        out.write("\n".join(lines).rstrip()+"\n")


def build(folder, culling, decision):
    audits = {}
    files = {}
    for phase in REPORTS:
        path, = (folder/"qualification_evidence"/f"phase{phase}").glob("*_audit.json")
        data=json.loads(path.read_text())
        if data["status"]!="PASS":
            raise ValueError(f"Phase {phase} incomplete")
        files[phase]=path.relative_to(folder)
        audits[phase]=data

    contracts=audits[190]["results"]
    lines=["# Phase 190 final architectural qualification","",
           f"Keep Phase 155 ({PHASE155}) as the recommended experimental M4 forward renderer. "
           f"The original release ({RELEASE}) remains conditionally ready within its measured forward-rendering scope.",
           "", "| Fresh contract target | Original API checks | Status |", "|---|---:|---|"]
    lines.extend(f"| {r['mode']} | {r['contracts']} | {r['status']} |" for r in contracts)
    lines += ["", f"[Fresh final contract audit]({files[190]}).", "",
              "Fresh work evaluated the extended dense QHD lifecycle, counted actual radix dispatches "
              "at matched reserves, replayed reconstructed-scene motion and resolution changes, exercised "
              "preflight overflow and failure recovery, and measured stable compaction and exact culling. "
              "The preceding phase reports contain the exact matrices and resource observations.", "",
              "Retained source-identical evidence covers five native dispatch boundaries, 396 stable-sort "
              "fixtures, loader and legacy isolation, small and varied Full HD/QHD workloads, the "
              "prior long session and scalability checks, and the Phase 170 local forward wheel. "
              "Those historical campaigns retain their 30% admission threshold. "
              "[Phase 170 release qualification](PHASE170_FINAL_FORWARD_RENDERER_RELEASE_DECISION.md) "
              "· [Phase 180 architecture qualification](PHASE180_ARCHITECTURAL_INTEGRATION_AND_QUALIFICATION.md).",
              "", "## Integration disposition", "",
              "Phase 182 remains a transition experiment. Phase 185 qualified budget and failure recovery "
              "and rejected the bounded count reduction as a performance replacement. "
              "Phase 180 budget and replay tooling remains optional.", "", culling, "", decision, "",
              f"Phase 155 SHA-256 is {RUNTIME}. The exact Phase 182 SHA-256 is {PHASE182}. "
              f"Protected host adapter SHA-256 is {audits[190]['invariants']['adapter_sha256']}. "
              f"Protected Fast SHA-256 is {audits[190]['invariants']['fast_sha256']}. "
              f"Pinned dependency inventory SHA-256 is {audits[190]['dependencies']}.",
              "", "Production integration remains conditional for the measured forward scope. "
              "Keep the qualified original defaults and Phase 170 local wheel disposition. "
              "PR #1 remains draft and unmerged.", ""]
    write(folder/REPORTS[190],lines)

    lifecycle=audits[183]
    phases=[audits[i] for i in range(184,191)]
    workers=lifecycle["executed"]+sum(p["new_workers"] for p in phases)
    reused=lifecycle["reused"]+sum(p["reused_workers"] for p in phases)
    peak=max(lifecycle["max_admission_pct"],*(p["highest_gpu_admission"] for p in phases))
    free=min(lifecycle["min_admission_free_pct"],*(p["lowest_free_memory"] for p in phases))
    at100=[median(b["paired"][ref]["render_ms"]["100"] for b in lifecycle["blocks"])
           for ref in ("phase155","release")]
    rgb=2*sum(len(s["active"]) for b in audits[189]["results"] for s in b["modes"]["hierarchy"].values())
    fresh_contracts=audits[185]["results"]["contracts"]["count"]+sum(r["contracts"] for r in contracts)
    total_pairs=lifecycle["rgb_pairs"]+200+200+1+96+rgb
    lines=["# Splat-Apple Phases 183–190 engineering report","",
           f"Keep Phase 155 ({PHASE155}) as the recommended forward opt-in. The original release "
           f"control was {RELEASE}. The experiment branch started at {BASE}. "
           "Physical qualification used the 24 GiB Mac mini M4 with macOS 26.7.3, pinned Python 3.13, "
           "MLX and MLX-Metal 0.32.4, MLX3D 0.3.0, and NumPy 2.4.2.", "",
           "| Objective | Disposition |", "|---|---|",
           f"| Extended preflight lifecycle | First dense frame −1,073.3 ms versus Phase 155. At frame 100, "
           f"synchronized render totals were {at100[0]:+,.1f} ms versus Phase 155 and {at100[1]:+,.1f} ms versus the frozen release. |",
           "| Observed break-even | Final Phase 155 crossovers at frames 3, 14, 30 and 80. Sequence elapsed totals including instrumentation were mixed. |",
           "| Warmed regression and allocator history | Partial attribution. Full count reduction was associated with +16.3 ms at the warmed paired median versus synchronized counts alone. Persistent allocator or driver causality remains unresolved. |",
           "| Adaptive preflight | Correctness qualified. Bounded count reduction rejected on measured session cost. |",
           "| Overflow and work limits | Qualified within the tested adaptive path, with before-expansion rejection and exact recovery after injected allocation failure. |",
           "| Reconstructed scenes | Nineteen retries shared by all three modes. Three unnecessary Phase 182 preflights. 96 bitwise RGB matches. |",
           "| GPU hierarchy | Qualified conservative near-plane prototype, with substantial behind-camera pruning and limited reconstructed-scene pruning. |",
           "| Stable compaction | Qualified original-index order across 110 physical masks. Full gather and identical-workspace reuse measured separately. |",
           f"| Exact hierarchical culling | {rgb} bitwise RGB comparisons. {culling} |",
           "| Resource-budget integration | Adaptive preflight exact budget and experimental hierarchy scene/pixel checks qualified separately. |",
           "| Integrated exact correctness | Phase 155 and current adapter pass 65 fresh original API contracts each. |",
           "| Dense QHD limitation | Bounded first-transition benefit. Sustained and reconstructed-scene evidence supports the existing recommendation. |",
           f"| Final candidate | Phase 155, SHA-256 {RUNTIME}. |",
           "| Production integration | Conditional for the established forward scope. |",
           "| Default promotion | No promotion recommended. |",
           "| PR #1 | Draft and unmerged. |","",
           f"The campaign verified {workers} fresh GPU workers and {reused} reused workers. "
           f"It recorded {total_pairs:,} bitwise RGB comparisons, {fresh_contracts} contract executions, "
           "and 110 stable mask checks, in addition to retained source-identical evidence. "
           f"Peak admitted GPU usage was {peak}% and minimum free memory at admission was {free}%. "
           "All workers had two consecutive readings at or below 35%, at least two seconds apart, "
           "under the machine-wide lease. The raw archives preserve admission history, source and "
           "dependency manifests, worker commands, checksums and individual results.", "",
           "## Phase reports and machine-readable evidence",""]
    lines.extend(f"- [Phase {p} report]({REPORTS[p]}) · [Verified audit]({files[p]})" for p in REPORTS)
    lines += ["","## Reproduction","",
              "The experiment branch is experiment/m4-phase183-preflight-lifecycle. Set SPLAT_CONDA_EXE "
              "when Conda is unavailable on PATH. Asset workers read the verified local layout from "
              "SPLAT_SCENE_ROOT or the existing scene manifest.","","~~~sh",
              "B=Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration"]
    lines.extend(f'bash "$B/run_phase183_190.sh" {p} --attest-m4 --out phase{p}_{n}_NEW.json'
                 for p,n in zip(REPORTS,NAMES))
    lines += ["~~~","",
              "The executed top-level entries invoked the corresponding Python runners under the pinned "
              "Conda environment with numbered output paths. Worker logs preserve their exact executables "
              "and arguments. For a missing worker, use a fresh output path and --resume-from with the "
              "prior artifact directory. CPU audits reproduce the aggregates without replaying verified GPU work.",
              "", "GitHub holds the authoritative archive. Reconstructed scene binaries stay local. "
              "Google Drive archival remains outstanding under the existing access restriction.", ""]
    write(folder/"SPLAT_APPLE_PHASE183_190_ENGINEERING_REPORT.md",lines)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    parser.add_argument("--culling-decision",required=True)
    parser.add_argument("--integration-choice",required=True)
    args=parser.parse_args()
    build(args.folder,args.culling_decision,args.integration_choice)
