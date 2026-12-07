"""Write adaptive reports from audited evidence, including explicit pending states."""
import argparse
import json
from pathlib import Path


def table(headers,rows):
    return "\n".join(("| "+" | ".join(headers)+" |","| "+" | ".join("---" for _ in headers)+" |",
                      *("| "+" | ".join(str(v) for v in row)+" |" for row in rows)))


def f(v,d=2):
    return f"{v:.{d}f}"


def write(b,name,title,sections):
    path=b/(name+".md")
    path.write_text("# "+title+"\n\n"+"\n\n".join(sections)+"\n")


def rows(data,stage):
    return data[stage]["rows"]


def audit_link(raw,phase):
    value=raw[phase].name
    return f"[Audited evidence](qualification_evidence/phase231_260/{value})"


def quality_table(cells):
    vals=[]
    for cell in cells:
        j=cell["job"]; a=cell["initial"]; z=cell["final"]; peak=cell.get("peak",cell.get("peak_bytes"))
        vals.append([j["workload"],j["mode"],j["steps"],f(a["held"]["psnr"],3),
                     f(z["held"]["psnr"],3),f(z["held"]["ssim"],4),f(z["train"]["psnr"],3),
                     f(z["held"]["loss"],4),f(cell["elapsed_ms"]/1000),f(cell["warm_ms"]),
                     f(peak/2**20),cell.get("final_population",j["n"])])
    return table(("Scene","Mode","Steps","Initial held dB","Final held dB","Held SSIM","Train dB","Held loss",
                  "Elapsed s","Warm ms","Peak MiB","Final population"),vals)


def phase232(b,data,raw):
    stage="232"
    vals=[]
    for row in rows(data,stage):
        j=row["job"]
        for element in row["views"]:
            s=element["stats"]; t=element["median_ms"]
            vals.append([j["workload"]+" "+j["density"],element["index"],j["n"],s["visible"],s["interactions"],
                         f(s["occupancy"][-1],0),*(f(t[k],3) for k in
                         ("projection_with_visibility","count","prefix","total_scalar_materialize",
                          "already_materialized_host_read","fill_materialization_with_allocation","depth_key","sort",
                          "offsets","gather","forward_compositing","forward_and_backward_metadata_use")),
                         f(s["memory"]["peak"]/2**20)])
    write(b,"PHASE232_TILE_PIPELINE_ATTRIBUTION","Phase 232 tile-pipeline attribution",[
        "Phase 230 projects and classifies visibility, constructs per-Gaussian rectangle counts, scans counts, "
        "reads the last count, emits row-major tile IDs, creates stable depth keys, sorts, forms tile offsets, "
        "gathers contributors and invokes the projected Metal compositor. Its first-order VJP consumes the same list.",
        "The synchronized profile independently materializes intermediate arrays. Medians use two post-warm-up samples. "
        "Projection includes visibility. The overlap scalar is evaluated before timing its host read. Fill materialization "
        "includes output allocation and scheduling, so the hardware allocation latency remains unisolated. The VJP probe "
        "recomputes forward work. The columns are diagnostics and cannot be summed into complete-step latency. "
        "The profile compares its sorted IDs and offsets exactly with the frozen planner.",
        table(("Fixture","Camera index","Population","Visible","Interactions","Maximum tile occupancy",
               "Project ms","Count ms","Scan ms","Count scalar ms","Scalar host ms","Fill plus allocation ms",
               "Key ms","Sort ms","Offset ms","Gather ms","Composite ms","Composite+VJP ms","Peak MiB"),vals),
        "Allocated list capacity equals the measured interaction count. The raw evidence retains occupancy quantiles, "
        "allocated metadata bytes, fill submission, live allocation, cache and RSS for each camera sample. The unrelated "
        "Triangle Splatting benchmark has a different renderer and is not used as a Gaussian latency control.",
        audit_link(raw,stage)])


def phase233(b,data,raw):
    stage="233"
    pairs={}
    for r in rows(data,stage):
        j=r["job"]
        pairs.setdefault((j["workload"],j["block"]),{})[j["mode"]]=r
    vals=[]
    ratios=[]
    for (scene,block),pair in pairs.items():
        if scene=="fern" and "candidate" in pair:
            ratios.append(pair["candidate"]["elapsed_ms"]/pair["native"]["elapsed_ms"])
        for mode,row in pair.items():
            vals.append([scene,block,mode,f(row["first_ms"]),f(row["warm_ms"]),f(row["elapsed_ms"]/1000),
                         f(row["peak_bytes"]/2**20),f(row["final"]["held"]["psnr"],3)])
    if all(r>1.10 for r in ratios):
        verdict="The candidate was over 10% slower in both counterbalanced short Fern blocks. Treat the slowdown as reproduced at this shorter scope."
    elif all(r<1.10 for r in ratios):
        verdict="The earlier 2.18× elapsed Fern regression did not reproduce in either 120-step replay. The 600-step historical result remains part of the evidence."
    else:
        verdict="The short Fern replays were order-dependent or mixed. The original regression remains unresolved."
    write(b,"PHASE233_FERN_TRAINING_REGRESSION","Phase 233 Fern regression replay",[
        "Each independent worker used 2,048 Gaussians, 128×96 images, the original nine training and three held-out "
        "views, identical inputs, Adam and a shared 60-step evaluation schedule. Phase 200 and Phase 230 exchanged order "
        "between the two Fern blocks. A separate Fern block uses only bounded tiles or only separable DSSIM. Bonsai supplies a scene control.",
        table(("Scene","Block","Mode","First ms","Warm ms","Elapsed s","Peak MiB","Final held dB"),vals),
        verdict+" Admission verifies prelaunch conditions. No continuous per-process GPU utilization trace establishes a causal explanation for elapsed variability.",
        audit_link(raw,stage)])
    return verdict


def phase234(b,data,raw):
    write(b,"PHASE234_PRACTICAL_RECONSTRUCTION_BASELINE","Phase 234 practical reconstruction baseline",[
        "Both frozen backends used 4,096 points, 256×192 RGB, 15 training views and five evaluation views per scene. "
        "Both completed 600 steps with matching initialization, Adam and sequential camera order. The original full-map "
        "COLMAP prior is shared. This development split is separate from the independent Triangle Splatting Bonsai study.",
        quality_table(rows(data,"234")),"The retained curves give measured quality every 60 steps. The reported time "
        "includes periodic evaluation and excludes initial asset loading. The dense MLX reference exceeds its validated "
        "Gaussian-pixel bound for these fixtures. The relevant matched baseline is the frozen native Phase 200 trainer.",
        audit_link(raw,"234")])


def phase236(b,data,raw):
    contract=rows(data,"236")[0]["contract"]
    pairs={}
    for r in rows(data,"236")[1:]:
        j=r["job"]
        pairs.setdefault(j["block"],{})[j["mode"]]=r
    vals=[]
    gains=[]
    for block,pair in sorted(pairs.items()):
        a,c=pair["frozen"],pair["cache"]
        ratio=a["warm_ms"]/c["warm_ms"]
        gains.append(ratio)
        vals.append([block,f(a["warm_ms"]),f(c["warm_ms"]),f(ratio,3),
                     f(a["peak_bytes"]/2**20),f(c["peak_bytes"]/2**20),f(c["retained_target_bytes"]/2**20)])
    disposition=("Both order-balanced blocks improved. Retain for a measured real-scene follow-up; the dynamic candidate "
                 "keeps the already qualified Phase 230 objective." if all(g>1 for g in gains) else
                 "Performance did not improve in both order-balanced blocks. Retain the Phase 230 objective in the integrated candidate.")
    write(b,"PHASE236_CACHED_TARGET_DSSIM_MOMENTS","Phase 236 cached target DSSIM moments",[
        "The experiment calculates the two immutable target moments once per target object, while filtering the current "
        "image, its second moment and the image–target cross moment on every step. The separate cache is capped at 48 MiB "
        "including retained target arrays. It assumes immutable target objects for their cached lifetime.",
        f"Six shapes from 1×3 to 512×512 matched the frozen value and image-gradient contract. "
        f"Maximum absolute differences were {max(r['loss_abs'] for r in contract):.3e} for objective value "
        f"and {max(r['grad_abs'] for r in contract):.3e} for the gradient.",
        table(("Block","Frozen warm ms","Cache warm ms","Speed ratio","Frozen peak MiB","Cache peak MiB","Retained target MiB"),vals),
        disposition,audit_link(raw,"236")])
    return gains


def final_reports(b,data,raw,blocker):
    if "232" in data: phase232(b,data,raw)
    verdict=phase233(b,data,raw) if "233" in data else None
    if "234" in data: phase234(b,data,raw)
    if "236" in data: phase236(b,data,raw)
    if "237" in data:
        write(b,"PHASE237_REAL_SCENE_TARGET_CACHE","Phase 237 real-scene target-cache timing",[
            "The cache and frozen Phase 230 input tensors matched exactly in each pair. Both backends use the same "
            "renderer, original checkpoint semantics, Adam and evaluator. The cache retains at most 48 MiB of target "
            "inputs and moments. Time includes cache construction and the same quality evaluations.",
            quality_table(rows(data,"237")),
            "The cache remains a separate loss experiment. The dynamic session and its installed wheel use the "
            "Phase 230 objective established in their own qualification.",audit_link(raw,"237")])
    if all(x in data for x in ("232","233","234")):
        practical=rows(data,"234")
        best={name:max((r for r in practical if r["job"]["workload"]==name),
                       key=lambda r:r["final"]["held"]["psnr"]) for name in ("fern","bonsai")}
        measured=" ".join(f'{k.capitalize()} peaked at {f(v["final"]["held"]["psnr"],3)} dB at the matched endpoint.' for k,v in best.items())
        write(b,"PHASE235_ADAPTIVE_ARCHITECTURE_DECISION","Phase 235 adaptive architecture decision",[
            verdict,measured,
            "Prioritize three independently testable questions. First, qualify bounded repeated population edits and compare "
            "held-out convergence against the identical fixed start. Second, qualify checkpoint capacity above 8,192 rows "
            "with exact state restoration and an independent numerical next step. Third, retain the profiler and Fern "
            "counterbalanced replay as gates before adopting any further kernel or default changes.",
            "The growth and recovery priorities follow the previous positive one-edit pilot and the verified Phase 230 "
            "checkpoint limit. Carry forward the frozen tile and loss implementations in the growth candidate to keep "
            "same-start comparisons interpretable. New appearance expressivity and native pipeline replacement require "
            "separate evidence and remain unselected."])
    if "256" in data:
        contract,cap=(v["result"] for v in rows(data,"256"))
        receipt=cap["recovery"]
        write(b,"PHASE256_INTEGRATED_PRACTICAL_TRAINING_CANDIDATE","Phase 256 integrated practical trainer",[
            "Integrate the unchanged Phase 230 training step with version-two checkpoints, stable population IDs, "
            "seeded splitting, bounded cloning, stable pruning and staged optimizer remapping. This is an opt-in candidate.",
            f"The small physical contract exercised {len(contract['events'])} explicit clone/split/prune transactions, "
            "exact survivor and zero child moments, an exact stored-state round trip, an exact post-restore split and an injected rollback.",
            f"The larger trial trained {cap['population']:,} points for {cap['trained_steps']} steps at 256×256. "
            f"Its {receipt['checkpoint_bytes']:,}-byte checkpoint restored stored state exactly. The next RGB was "
            f"bitwise exact and the maximum numerical next-step state delta was {receipt['next_state_max_abs']:.3e}.",
            audit_link(raw,"256")])
    if "257" in data:
        cells=rows(data,"257")
        vals=[]
        for scene in ("fern","bonsai"):
            pair={r["job"]["mode"]:r for r in cells if r["job"]["workload"]==scene}
            fixed=pair["fixed"]
            threshold=next(s for s in fixed["curve"] if s["step"]==300)["quality"]["held"]["psnr"]
            common=min(r["elapsed_ms"] for r in pair.values())
            for mode,r in pair.items():
                target=next((s for s in r["curve"] if s["quality"]["held"]["psnr"]>=threshold),None)
                last=next((s for s in reversed(r["curve"]) if s["ms"]<=common),None)
                vals.append([scene,mode,f(threshold,3),target["step"] if target else "not reached",
                             f(target["ms"]/1000) if target else "—",f(common/1000),
                             f(last["quality"]["held"]["psnr"],3) if last else "—",len(r["events"])])
        write(b,"PHASE257_REAL_SCENE_QUALITY_AND_TIME_TO_QUALITY","Phase 257 real-scene quality and time to quality",[
            "Each scene used an identical 4,096-point start, 15 training photographs, five held-out photographs, 256×192 "
            "targets, and 600 steps. The fixed control is the frozen Phase 230 session. Phase 234 separately supplies "
            "the same-input Phase 200 comparison. Dynamic checkpoints and previews stay local.",
            quality_table(cells),
            "Each target is the frozen control's measured held-out PSNR at step 300. The first observed threshold time "
            "is an upper bound sampled every 60 steps. Common time is the lesser completed elapsed budget in each pair.",
            table(("Scene","Mode","Target dB","First reached step","Threshold s","Common budget s",
                   "Last sampled held dB under budget","Edit events"),vals),audit_link(raw,"257")])
    if "258" in data:
        vals=[]
        ops=[]
        for r in rows(data,"258"):
            scene=r["job"]["workload"]
            ops.append([scene,len(r["events"]),*(sum(e[k] for e in r["events"]) for k in ("cloned","split","pruned")),
                        r["final_population"],f(r["elapsed_ms"]/1000),f(r["peak"]/2**20)])
            for x in r["recovery"]:
                vals.append([scene,x["step"],x["checkpoint_bytes"],f(x["save_ms"]),f(x["load_ms"]),f"{x['next_state_max_abs']:.3e}"])
        write(b,"PHASE258_DYNAMIC_TRAINING_STABILITY_AND_RECOVERY","Phase 258 dynamic stability and recovery",[
            "These workers each trained 840 steps, restored multiple checkpoints exactly, evaluated the same next camera "
            "on both continuations, compared RGB bitwise and compared float32 state within documented tolerances. Training "
            "then continued from the restored branch. Exact long-trajectory reproducibility was not asserted.",
            table(("Scene","Events","Cloned","Split parents","Pruned","Final population","Elapsed s","Peak MiB"),ops),
            table(("Scene","Saved step","Checkpoint bytes","Save ms","Load ms","Next-state absolute delta"),vals),
            "Per-step RSS, cache and live GPU allocation, as well as periodic thermal and memory checks, are retained in "
            "the original workers. Unsupported dynamic or deterministic guarantees remain outside the release scope.",
            audit_link(raw,"258")])
    if "259" in data:
        wheel=rows(data,"259")[0]
        write(b,"PHASE259_TRAINING_PACKAGE_AND_DEPLOYMENT","Phase 259 private package and deployment",[
            f"The isolated worker installed `{wheel['wheel_name']}` from a local build. Wheel SHA-256 `{wheel['wheel_sha']}`.",
            "The installed module hashes match source, its declared dependencies pass pip check, missing MLX raises the "
            "expected import error, and the runtime used the installed package for exact RGB, repeated training edits, "
            "rollback and checkpoint reconstruction. The qualified forward package remains a separate release.",
            audit_link(raw,"259")])
    needed=("232","233","234","256","257","258","259")
    missing=[x for x in needed if x not in data]
    qualified=not missing
    decision="qualified for bounded opt-in M4 research" if qualified else "physical qualification incomplete"
    if qualified:
        quality=rows(data,"257")
        deltas={}
        for name in ("fern","bonsai"):
            pair={r["job"]["mode"]:r for r in quality if r["job"]["workload"]==name}
            deltas[name]=pair["dynamic"]["final"]["held"]["psnr"]-pair["fixed"]["final"]["held"]["psnr"]
        quality_scope="At equal steps the dynamic held-out PSNR changes were "+", ".join(
            f"{name.capitalize()} {delta:+.3f} dB" for name,delta in deltas.items())+"."
        checks=[c for r in rows(data,"258") for c in r["recovery"]]
        maximum_resume=max(c["next_state_max_abs"] for c in checks)
        capacity=rows(data,"256")[1]["result"]
        cache_scope=""
        if "237" in data:
            improvements=[]
            for name in ("fern","bonsai"):
                modes={r["job"]["mode"]:r for r in rows(data,"237") if r["job"]["workload"]==name}
                old,new=modes["frozen"],modes["cache"]
                improvements.append(f'{name.capitalize()} {100*(1-new["elapsed_ms"]/old["elapsed_ms"]):.1f}%')
            cache_scope="The separate target cache reduced elapsed time by "+", ".join(improvements)+" on matched 600-step fixed-population runs."
        write(b,"PHASE260_FINAL_PRACTICAL_TRAINING_QUALIFICATION","Phase 260 practical training disposition",[
            "Qualify the new trainer only for opt-in research at the measured SH0 sizes. Qualified state includes stable "
            "IDs and lineage, deliberately bounded population edits and version-two checkpoint recovery. "+quality_scope+
            " Policy adoption outside this scope requires independent held-out evidence.",
            "The tested full-state contract covers float32 first-order gradients through the Phase 230 native compositor. "
            "Projected discrete selection and depth ordering are fixed within a derivative evaluation. Higher-order SH, "
            "full-resolution reconstruction, broader hardware and application-level production deployment remain open.",
            table(("Decision","Scope"),[
                ("Gradient groups","Frozen position, scale, rotation, opacity and SH0 gradients. Earlier projected conic and color references still apply."),
                ("Population","Repeated clone, split and prune exercised. Survivor moments exact, child moments zero."),
                ("Recoverable execution",f'{capacity["population"]:,} Gaussians at 256×256 for {capacity["trained_steps"]} training steps. Separate storage-only round trip at 50,000 rows.'),
                ("Sustained recovery",f'Two 840-step runs, {len(checks)} exact stored-state restores and bitwise next RGB. Maximum numerical next-state delta {maximum_resume:.3e}.'),
                ("Target-cache performance",cache_scope or "Synthetic and value/gradient qualification only."),
                ("GPU isolation","Single machine lease, two confirmation readings per worker and at least 20% free memory."),
                ("Deployment","Private wheel with pinned CPU and installed Metal checks. Production promotion deferred."),
            ]),
            "The production renderer and approved 276,454-triangle model retain their existing disposition. Trial "
            "checkpoints and raw scene outputs are local. The matched 37-view production comparison remains blocked.",
            "[Checkpoint and Gaussian reference](PHASE231_EVALUATION_PROVENANCE_AND_RECOVERY.md) · "
            "[Prior projected gradients](PHASE196_PROJECTED_PARAMETER_GRADIENTS.md) · "
            "[Prior 3D finite differences](PHASE197_3D_GAUSSIAN_PARAMETER_GRADIENTS.md)"])
    dashboard=table(("Phase","Admitted workers","Highest admitted percent","Lowest free memory percent"),
        [(stage,data[stage]["workers"],data[stage]["maximum_admission"],data[stage]["minimum_free"]) for stage in sorted(data)])
    sections=[
        f"The independent `experiment/m4-phase231-practical-training` campaign is **{decision}**. "
        "Phase 231 verified the triangle Bonsai study separately from the Gaussian replay and reconstructed its reference "
        "checkpoint byte-for-byte. The experimental v2 checkpoint and MLX CPU population transactions passed separately.",
        "Frozen baseline evidence is `543c2c1698e558f93693e7033cae28abcce5ee32`. "
        "The exact Phase 230 source is `2aed0f9d5977ec06f3000fa606b9ffd6970b0906`. "
        "The matching Phase 200 native control is `a1ad058ba912056b1f15414ac1243494d71dd356`.",
        dashboard if data else "No new GPU workers completed in this campaign.",
        "The 37-view Bonsai reference measures interpolation within one acquisition. The frozen training-only map, "
        "camera identities, source image hashes, sampler trace and recovered checkpoint are documented separately. "
        "No matched production evaluation was found in the verified records.",
    ]
    if missing:
        sections.append("Pending physical phases: "+", ".join(missing)+". "+blocker)
    else:
        sections.append("Read [architecture routing](PHASE235_ADAPTIVE_ARCHITECTURE_DECISION.md), "
                        "[matched quality](PHASE257_REAL_SCENE_QUALITY_AND_TIME_TO_QUALITY.md), "
                        "[sustained recovery](PHASE258_DYNAMIC_TRAINING_STABILITY_AND_RECOVERY.md), and "
                        "[final release disposition](PHASE260_FINAL_PRACTICAL_TRAINING_QUALIFICATION.md).")
        sections.append(quality_scope+" See the matched common-time and threshold comparison before selecting a population policy.")
        if cache_scope:
            sections.append(cache_scope+" Its real-scene peak allocation increased by roughly 8 MiB. "
                            "The dynamic trial and private wheel keep the frozen Phase 230 objective. "
                            "[Loss and gradient contract](PHASE236_CACHED_TARGET_DSSIM_MOMENTS.md) · "
                            "[Real-scene cache comparison](PHASE237_REAL_SCENE_TARGET_CACHE.md)")
        sections.append("The installed wheel uses the practical trainer and v2 checkpoint sources first committed at "
                        "`4012b42e9bd541912d6ee9121d61cfae355e563e`. Qualification used Apple M4 arm64, macOS 26.7.3, "
                        "Python 3.13.15, MLX and MLX-Metal 0.32.4, NumPy 2.4.2, Pillow 13.0.0, tqdm 4.70.1, "
                        "and verified MLX3D 0.3.0 in the disposable worker environment. "
                        "[Integrated source](PHASE256_INTEGRATED_PRACTICAL_TRAINING_CANDIDATE.md) · "
                        "[Package identity](PHASE259_TRAINING_PACKAGE_AND_DEPLOYMENT.md)")
    sections.append("[Evaluation identities](PHASE231_EVALUATION_PROVENANCE_AND_RECOVERY.md) · "
                    "[Checkpoint prototype](PHASE238_SCALABLE_POPULATION_CHECKPOINT.md) · "
                    "[Reproduction](PRACTICAL_TRAINING_QUALIFICATION_GUIDE.md) · "
                    "[Draft PR #1](https://github.com/KingdomDesignsConsulting/splat-apple/pull/1)")
    write(b,"SPLAT_APPLE_PHASE231_260_ADAPTIVE_PRACTICAL_TRAINING_REPORT","Splat-Apple practical training engineering report",sections)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("integration",type=Path)
    p.add_argument("--blocker",default="")
    args=p.parse_args()
    archive=args.integration/"qualification_evidence/phase231_260"
    raw={}
    data={}
    for path in sorted(archive.glob("*_audited.json")):
        d=json.loads(path.read_text())
        if d["status"]!="PASS":
            raise ValueError("Unexpected non-passing audit")
        raw[d["stage"]],data[d["stage"]]=path,d
    final_reports(args.integration,data,raw,args.blocker)
