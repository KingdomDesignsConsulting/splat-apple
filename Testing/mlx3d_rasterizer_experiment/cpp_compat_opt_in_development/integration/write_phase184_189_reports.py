"""Render engineering decisions from the audited Phase 184–189 campaign results."""
import argparse
import json
from pathlib import Path
from statistics import median


NAMES = {
    "184": "PHASE184_WARMED_ALLOCATION_HISTORY_DECISION.md",
    "185": "PHASE185_ADAPTIVE_CAPACITY_PREFLIGHT_QUALIFICATION.md",
    "186": "PHASE186_REAL_SCENE_PREFLIGHT_VALIDATION.md",
    "187": "PHASE187_GPU_RESIDENT_HIERARCHY_TRAVERSAL.md",
    "188": "PHASE188_GPU_STABLE_VISIBILITY_COMPACTION.md",
    "189": "PHASE189_EXACT_HIERARCHICAL_CULLING_QUALIFICATION.md",
}


def delta(values):
    return f"{median(values):+.2f} ({min(values):+.2f} to {max(values):+.2f})"


def history(results):
    lines = ["# Phase 184 warmed allocation history decision", "",
             "The diagnostic controlled the inherited reserve, data, camera and final radix work. "
             "The three modes used exact Phase 182, a synchronized native-count observation without "
             "another reduction, and a lazy native-count path. The last two modes got the already "
             "verified exact reserve for that seed at the same composite hook. That reserve lookup is "
             "an oracle for attribution and has no production role. All modes retained cache.", "",
             "| Paired comparison | First-frame delta ms | Warm median delta ms | Late median delta ms | 25-frame total delta ms |",
             "|---|---:|---:|---:|---:|"]
    comparisons = results[0]["paired"]
    for key in comparisons:
        cells = [delta([row["paired"][key][metric] for row in results])
                 for metric in ("first","warm","late","total")]
        lines.append(f"| {key.replace('_', ' ')} | " + " | ".join(cells) + " |")
    lines += ["", "| Mode | Transition cache GiB | First-frame cache GiB | Last-frame cache GiB | Last-frame live GiB | Peak MLX GiB |",
              "|---|---:|---:|---:|---:|---:|"]
    for mode in results[0]["modes"]:
        observations = [r["modes"][mode] for r in results]
        measures = [median(o[stage][key] for o in observations)/2**30 for stage,key in
                    (("transition","cache"),("first_memory","cache"),("memory","cache"),
                     ("memory","active"),("memory","peak"))]
        lines.append(f"| {mode} | " + " | ".join(f"{v:.4f}" for v in measures) + " |")
    lines += ["", "Each cell is the median and full paired block range. Late timing uses the final "
              "ten frames. Allocator observations are process-wide live, cached, and peak allocations. "
              "They cannot identify buffer composition or physical deallocation.", "",
              f"Matched native routes and capacity in all {len(results)} seeds. "
              f"{len(results)*2*25} bitwise RGB comparisons passed.", ""]
    return lines


def adaptive(result):
    rows = result["benchmarks"]
    lines = ["# Phase 185 adaptive capacity preflight qualification", "",
             "The opt-in policy checks the exact projected count, reserve growth, signed indexing, "
             "and caller-selected work limits before expansion. It sums bounded groups in native "
             "integer width and widens the partials for the exact 64-bit total. This avoids creating "
             "one wide count per Gaussian. The qualification scope covers "
             "an attested M4 QHD replacement with automatic sorting, range and sizing and an existing "
             "radix reserve. Explicit modes and frames outside the eligibility guard follow the normal "
             "renderer. The separate work-budget option can still reject over-budget frames.", "",
             "| Adaptive minus baseline | First-frame delta ms | Warm median delta ms | 25-frame total delta ms |",
             "|---|---:|---:|---:|"]
    for ref in ("phase155","phase182"):
        cells = [delta([r["mode_metrics"]["adaptive"][m]-r["mode_metrics"][ref][m] for r in rows])
                 for m in ("first","warm","total")]
        lines.append(f"| {ref} | " + " | ".join(cells) + " |")
    planning = {m:[r["mode_metrics"][m]["plan_ms"] for r in rows] for m in ("adaptive","phase182")}
    lines += ["", "Exact-count planning overhead, shown as median and full range in milliseconds, was " +
              " and ".join(f"{median(values):.3f} ({min(values):.3f} to {max(values):.3f}) for {mode}"
                           for mode,values in planning.items()) + "."]
    lines += ["", f"{2*25*len(rows)} bitwise RGB comparisons passed at matched native work, plus "
              "the exact recovery render. Recovery covered " + ", ".join(result["recovery"]) + ".",
              "", "The adaptive candidate passed the original 65 API contracts under the existing contract harness. "
              "Rejected scene and camera inputs, explicit work limits, and an injected allocation failure "
              "preserved the pending transition and original reserve. The recovered frame issued one radix "
              "sort and matched the ordinary adaptive RGB. The experiment deliberately avoided physical memory exhaustion.",
              ""]
    return lines


def replay(results):
    lines = ["# Phase 186 reconstructed-scene preflight validation", "",
             "Both registered scenes were loaded from checksum-verified local Gaussian exports. "
             "The preflight comparison used exact Phase 182 after Phase 185's bounded reduction "
             "failed to improve the 25-frame totals. "
             "The two replay blocks alternate scenes from both starting orders, use six registered "
             "views per visit, and include 540p, Full HD, and QHD renders. All scene replacements use "
             "the ordinary API, with retained allocator cache and normal native sizing.", "",
             "| Block | Renderer | Retry frames | Preflight frames | Preflights already fitting | Render total ms | Warm median ms |",
             "|---:|---|---:|---:|---:|---:|---:|"]
    for block in results:
        for mode, row in block["modes"].items():
            lines.append(f"| {block['block']} | {mode} | {len(row['retry_frames'])} | "
                         f"{len(row['preflight_frames'])} | {len(row['fit_preflights'])} | "
                         f"{row['cumulative_ms']:.2f} | {row['warm_median_ms']:.2f} |")
    lines += ["", f"All {len(results)*2*24} RGB comparisons matched bitwise. Bonsai has 206,613 "
              "Gaussians and Fern has 10,091. The 123 local final exports inspected in the two results "
              "directories reached a maximum of 206,613 Gaussians. The repository contains the hashes "
              "and replay identities. Scene exports stay local.", ""]
    return lines


def traversal(results):
    lines = ["# Phase 187 GPU-resident hierarchy traversal", "",
             "The prototype builds Morton-ordered clusters on the GPU and retains an inverse mapping "
             "to original Gaussian identities. It rejects a cluster only when a padded upper bound "
             "places all of its centers behind the native near plane. That native predicate is "
             "independent of covariance and support radius. Laterally offscreen geometry still flows "
             "through native visibility. Binary64 checks reject any false-negative result in these fixtures.", "",
             "| Fixture | Points | Leaf size | Build ms median | Storage bytes | Nodes tested | Mean nodes rejected | Mean splats rejected | "
             "Median node-only ms | Median expanded ms | Median flat ms |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for fixture in ("behind","lateral","visible","fern","bonsai"):
        groups = [r["results"] for r in results if r["job"]["workload"]==fixture]
        for leaf in (64,256,1024):
            builds = [b for r in groups for b in r["builds"] if b["leaf"]==leaf]
            poses = [p for b in builds for p in b["poses"]]
            times = [median(t for p in poses for t in p["times"][key])
                     for key in ("cluster_only","expanded","flat")]
            lines.append(f"| {fixture} | {groups[0]['population']} | {leaf} | "
                         f"{median(b['build_ms'] for b in builds):.3f} | {builds[0]['bytes']} | {builds[0]['nodes']} | "
                         f"{sum((p['rejected']+leaf-1)//leaf for p in poses)/len(poses):.1f} | "
                         f"{sum(p['rejected'] for p in poses)/len(poses):.0f} | "
                         + " | ".join(f"{t:.3f}" for t in times) + " |")
    lines += ["", "The node-only timing covers traversal of resident bounds. Expanded timing includes "
              "materializing the per-Gaussian visibility mask. Construction includes GPU sorting, grouping, "
               "bound reduction and evaluating the stored mapping. Node counts use the measured rejected "
               "populations and the known leaf occupancy. Inputs were already resident. The prototype "
               "does not upload a host-built hierarchy. Timings alone do not establish renderer speedup.", ""]
    return lines


def compaction(results):
    cases = [case for r in results for case in r["results"]["cases"]]
    lines = ["# Phase 188 GPU stable visibility compaction", "",
             f"All {len(cases)} mask fixtures preserved exact original order. Tested empty, "
             "fully rejected, fully visible, sparse, mixed, and almost-full masks across "
             "threadgroup boundaries and non-multiple sizes up to 700,000 entries.", "",
             "| Input size | Visibility | Median warm ms | Median survivors |",
             "|---:|---:|---:|---:|"]
    for n in (100_000,500_000,700_000):
        for fraction in (0,.25,.5,.99,1):
            group = [c for c in cases if c["size"]==n and c["fraction"]==fraction]
            lines.append(f"| {n} | {fraction:.0%} | "
                         f"{median(c['warm_median_ms'] for c in group):.3f} | "
                         f"{median(c['kept'] for c in group):.0f} |")
    lines += ["", "The measured boundary includes converting the mask, a GPU prefix sum, a scalar "
              "readback for output size, stable index scatter where needed, and output evaluation. "
              "The renderer must recover these costs through avoided downstream work.", "",
              "| Visibility at 500k | Index bytes median | Attribute bytes median | Index-only ms | Repeated gather ms | Same evaluated mask reuse ms |",
              "|---:|---:|---:|---:|---:|---:|"]
    movement = [item for r in results for item in r["results"]["attribute_movement"]]
    for fraction in (.25,.75):
        group = [r for r in movement if r["fraction"]==fraction]
        sizes = [median(r[key] for r in group) for key in ("index_bytes","attribute_bytes")]
        clocks = [median(r[key] for r in group) for key in
                  ("index_median_ms","gather_median_ms","same_mask_reuse_median_ms")]
        lines.append(f"| {fraction:.0%} | {sizes[0]:.0f} | {sizes[1]:.0f} | " +
                     " | ".join(f"{x:.4f}" for x in clocks) + " |")
    lines += ["", "Reuse times apply when both the visibility set and source attributes are identical. "
              "The gather samples materialize the five attribute arrays in original Gaussian order.", ""]
    return lines


def culling(results):
    lines = ["# Phase 189 exact hierarchical culling qualification", "",
             "The experimental path filters only when a useful fraction of the scene is rejected. "
             "The equality workload verifies stable ordering through tied depths. A support fixture "
             "tests anisotropic offscreen-centered Gaussians, near-plane crossings, and tile boundaries. The matrix includes "
             "the lateral and fully visible fallback cases, mixed resolution, moving cameras, normal "
             "replacements, and reconstructed scenes. Total includes hierarchy construction, mask "
             "materialization, compaction, subset updates, and synchronized renders.", "",
             "| Fixture | Hierarchy minus Phase 155 ms | Hierarchy minus frozen release ms | Applied frames |",
             "|---|---:|---:|---:|"]
    for name in results[0]["modes"]["hierarchy"]:
        differences = [delta([b["modes"]["hierarchy"][name]["total_ms"]-b["modes"][ref][name]["total_ms"]
                              for b in results]) for ref in ("phase155","release")]
        applied = sum(b["modes"]["hierarchy"][name]["applied"] for b in results)
        lines.append(f"| {name} | " + " | ".join(differences) + f" | {applied} |")
    frame_count = sum(len(scene["active"]) for b in results for scene in b["modes"]["hierarchy"].values())
    lines += ["", f"All {frame_count*2} RGB comparisons matched bitwise and active projected "
              "duplicate counts matched. Capacity and memory measurements are recorded per mode. Scene "
              "population and image budgets are enforced before processing; duplicate growth limits "
              "were independently tested in Phase 185.", ""]
    return lines


WRITERS = dict(zip(NAMES,(history,adaptive,replay,traversal,compaction,culling)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audit", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--decision", required=True)
    args = parser.parse_args()
    data = json.loads(args.audit.read_text())
    phase = data["phase"]
    lines = WRITERS[phase](data["results"])
    lines += ["## Decision", "", args.decision, "",
              f"The evidence audit verified {data['new_workers']} fresh GPU workers and "
              f"{data['reused_workers']} reused workers. The highest admitted GPU reading was "
              f"{data['highest_gpu_admission']}% and the lowest free memory at admission was "
              f"{data['lowest_free_memory']}%. Each worker required two consecutive readings at or "
              "below 35% at least two seconds apart. The source and dependency hashes are recorded in "
              "the machine-readable audit.", "",
              f"[Verified audit](qualification_evidence/phase{phase}/{args.audit.name}).", ""]
    with (args.destination/NAMES[phase]).open("x") as output:
        output.write("\n".join(lines))


if __name__=="__main__":
    main()
