# 04 — Adaptive engineering roadmap, Phases 291–320

## Objective

Turn the bounded, mathematically qualified SH0 research trainer into a more practically useful reconstruction system. The Phase 290 campaign demonstrated 50K recoverable synthetic training, but Bonsai development quality remains about 13 dB and the larger synthetic experiments do not establish useful real-scene reconstruction. Fix the evaluation and reconstruction foundation before adding expressive or computational complexity.

Start with the complete Phase 290 source/evidence snapshot `80469383977d19bc74df7b78003d5953726f88b9` for tooling. Keep the selected Phase 260 SH0 trainer `4012b42e9bd541912d6ee9121d61cfae355e563e`, original population policy, and frozen Phase 230 objective `2aed0f9d5977ec06f3000fa606b9ffd6970b0906` as controls. Do not treat the optional cache/SH1 experiments as accepted runtime features. Use the prepared active worktree; suggested next branch: `experiment/m4-phase291-reconstruction-foundation`. Verify actual state before any switch.

This is a proposed execution assignment when authorized by the owner, not a report of completed work. Follow the constitution and agent protocol. No GPU work begins until local preflight and explicit task authority are established.

## Phase allocation

| Phase | Default objective |
|---|---|
| 291 | Reverify source, host, agent permissions, evaluation inputs and failure records |
| 292 | Freeze independent training/development/final splits and provenance |
| 293 | Build or audit a training-only Gaussian sparse-map pipeline |
| 294 | Validate camera models, distortion, normalization and reprojection |
| 295 | Establish matched initialization/convergence baseline; first architecture review |
| 296 | Point-cloud coverage and sampling |
| 297 | Nearest-neighbor/local-density scale initialization |
| 298 | Opacity and initial appearance sensitivity |
| 299 | Learning-rate and optimization schedules |
| 300 | Longer reconstruction pilot and architecture review |
| 301 | Population selection margins and stable-ID diagnostics |
| 302 | Robust densification cadence and selection alternatives |
| 303 | Quaternion continuation failure localization |
| 304 | Recovery variability and controlled trajectory tests |
| 305 | Population/recovery decision review |
| 306 | Progressive 10K–25K real-scene training |
| 307 | Recoverable 50K real-scene trial where safe |
| 308 | Resolution or overlap expansion, one dimension at a time |
| 309 | Training budget and memory attribution |
| 310 | Scale and architecture review |
| 311 | Projection/VJP optimization if dominant |
| 312 | Loss optimization with population-sensitive validation |
| 313 | Native compositor/gradient accumulation if dense overlap dominates |
| 314 | Conditional target-cache or SH1 revisit, only with new evidence |
| 315 | Final adaptive candidate review |
| 316 | Freeze integrated candidate and independent regression contract |
| 317 | Real-scene quality, equal-time and time-to-quality comparison |
| 318 | Sustained recovery, numerical variability and resource qualification |
| 319 | Private package and trained-model rendering compatibility |
| 320 | Final disposition and prioritized successor roadmap |

Phases 291–295 are mandatory foundation objectives. Phases 296–315 are adaptive slots: reorder, combine, defer or replace with better-supported investigations. Reviews at 295, 300, 305, 310, 315 must reconcile results and identify next three priorities. Phases 316–320 close integration/qualification even if the earlier baseline remains strongest. Do not fill unused slots with invented experiments or PASS labels.

## Mandatory foundation

### 291 — Local preflight and evidence

Read the [technical state](02-TECHNICAL-STATE.md), Phase 290 report and guide. Verify Git HEAD, branch, clean state, source identities, protected paths, private asset availability, environment and existing GPU lease. Check both protected PRs, and confirm no new evidence supersedes the selection. Obtain actual sub-agent capability information and establish the task board. Inspect original Phase 287 failed attempt and successful retry, if available locally; retain both. Classify missing evidence as missing. Record exact commands.

### 292 — Evaluation protocol

Freeze distinct train, development and final evaluation roles before tuning. Record ordered image/view IDs, content hashes, camera models, intrinsics, extrinsics, masks, image resize/filter, color space, background, loss, evaluator revision/settings, random seeds, camera sampler and split construction. Declare quality targets and equivalence margins before independent validation. Do not reuse the same five development views as a fresh untouched holdout. If an independent final set cannot be constructed, state the limitation.

### 293 — Training-only map

For Bonsai, determine whether authorized local images and tools allow a new sparse reconstruction excluding reserved images from feature extraction/matching, track construction, triangulation, bundle adjustment and initialization. Use the original supplied map only as a clearly labeled legacy development control. Audit all registered training IDs, tracks, observation/keypoint indices, input hashes and sampler history. Keep independent evaluation cameras from contaminating training landmarks. If held-out pixels are used to localize poses against fixed landmarks, explicitly label the evaluation as within-acquisition interpolation; do not claim independence of camera estimation or generalization across acquisitions. Do not borrow the Triangle Splatting map or model as equivalent without checking coordinate conventions and permitted use. Preserve source datasets locally; publish permitted manifests and aggregate evidence, not private images. A missing COLMAP tool, dataset or permission is a blocker, not permission to fabricate a map.

### 294 — Camera accuracy

Trace actual COLMAP camera models, especially existing SIMPLE_RADIAL centered-pinhole approximation in Fern. Validate projection with independent numerical fixtures and reprojection against known landmarks, including resize, distortion, camera coordinate direction, principal point, scene normalization, and any image undistortion. Compare two internally consistent protocols: original approximation vs validated model or correctly undistorted images/intrinsics. Change only camera methodology initially and apply equivalent settings across all backends. Do not tune geometry against final evaluation views.

### 295 — Matched baseline

Establish a meaningful SH0 real-scene control with original objective and population policy. Fix initialization, sampler, camera protocol, optimizer, loss, population budget, resolution, steps and evaluation cadence. Measure initial and endpoint quality, equal-time quality, time to predeclared targets, per-view errors and artifacts. Record actual allocation and interactions. Choose the next three tracks on evidence, not the default table.

## Competing adaptive tracks

### A. Data provenance and evaluation

Continue if map provenance or leakage prevents defensible comparison. Audit training-only point coverage, localization quality, camera split balance and independent evaluation availability. Distinguish supplied-map development metrics from training-only reconstruction metrics. Use immutable manifests and avoid selecting the best candidate on the final evaluation set. Reserve final evaluation for preselected candidates. If final data are too scarce, report that rather than imply generalization.

### B. Camera calibration and distortion

Continue when residual patterns, reprojection or geometry checks suggest camera error. Validate supported distortion models, undistortion/resampling choices, intrinsics, depth conventions and normalization. Use independent CPU math references, edge and off-axis fixtures; if native projection changes, require relevant VJP and exact forward contracts for the derived path. Compare reconstruction and complete training, not reprojection alone.

### C. Initialization and spatial coverage

Audit initial point cloud coverage and density, point sampling, nearest-neighbor scales, opacity logits, rotation, SH0 initialization, scene bounds and visibility. Compare one factor at a time, then test interactions if justified. Use identical cameras and equal optimization budgets; avoid giving only the candidate favorable hyperparameter tuning. Track per-view and spatial failure cases, actual projected footprint and overlap, resource consequences and convergence. Larger population is not automatically better.

### D. Robust population decisions

Phase 267 found selected IDs diverging at step 120 in both Bonsai cache comparisons. Record selection scores, margins near eligibility thresholds, ranks, ties, stable IDs, clone/split/prune events and loss before/after each event. Distinguish small numerical perturbations from actual policy bugs. Test robustness using predeclared perturbations, equal growth budgets and independent seeds; investigate whether rank margin, stable tie-break, statistics smoothing or delayed edits genuinely improves quality. Do not force identical decisions in a free-training comparison; a fixed edit trace is permissible only as an attribution diagnostic. Preserve stable IDs, lineage, exact survivor moments, zero/reference-defined child moments and atomic transactions. Retain original cadence unless a reproducible better policy emerges.

### E. Convergence and optimization schedules

Compare longer SH0 training before increasing appearance degree. Investigate scale/opacity sensitivity, learning-rate groups, decay, population scheduling and justified regularization with matched tuning budgets. Compare equal-step and equal-time quality, sampled time to threshold and structural metrics. Measure time to useful quality rather than iterations alone. If SH1's early advantage persists under a better protocol, consider independent higher-band learning-rate, activation or regularization pilots; only revisit SH2/3 after an accepted practical SH1 result. Do not silently alter the objective or evaluate tuned candidates on the final reserved split.

### F. Real-scene scale

Extend from 4,096-start development runs to 10K, 25K and potentially 50K or 100K real-scene Gaussians where safe. Increase population, resolution and overlap one at a time. First check counts and byte arithmetic, then bounded correctness, repeated steps, checkpoint restore, sustained execution and convergence. Preserve the two-million interaction cap and all resource gates. Synthetic 50K/512x512/160-step recovery and 25K/256x256/840-step evidence are not real-scene performance guarantees. Report storage-only, executable, sustained, recoverable and reconstruction envelopes separately. Avoid duplicating datasets and checkpoints.

### G. Quaternion continuation and recovery

Preserve the Phase 287 original failure (two violating quaternion components, maximum 3.4394e-5) and successful retry. Inspect actual optimizer and quaternion parameterization, normalization, sign-equivalent rotations, near-degenerate inputs and floating-point accumulation. Compare stored state, rendered RGB, raw quaternion deltas, normalized rotational differences, gradient values and moments. Use independent directional derivatives and controlled same-state/same-camera repetition; compare fresh and restored branches across multiple steps with documented tolerance. Do not substitute rotation-equivalence metrics for the existing state contract without an independent mathematical rationale and separately reviewed contract. Test whether variability propagates into population decisions. If unresolved, explicitly retain recovery limitation; no blanket deterministic-resume claim.

### H. Native projection, loss and backward performance

Reprofile representative new real-scene workloads after the foundation changes. Phase 264 suggested projection+VJP dominates larger synthetic diagnostics, loss dominates small Fern, and compositor+VJP grows with overlap in Bonsai. Tile planning was relatively small. Select the actual leading cost. Consider projection VJP, target-dependent loss work, gradient accumulation, recomputation versus retention and synchronization. Verify arbitrary upstream gradients, independent numerical references, buffer lifetime and complete-step benefit. Separate diagnostic stages from ordinary timings; never sum overlapping measurements. Avoid native pipeline rewrite unless bounded comparative evidence supports it.

### I. Conditional target-cache revisit

Keep the cache experimental unless new evidence shows robust selection and comparable quality under independent matched runs. Validate cache identity (image hash, shape, dtype, device, mask, loss/window settings), eviction, reconstruction after checkpoint and memory budgets. Compare fixed/dynamic × frozen/cached cells. Predeclare quality-equivalence criteria. If the repeated Bonsai quality loss remains, reject integration and retain the isolated fixed-population evidence.

### J. Conditional SH1 revisit

The scoped mathematical contract passed but final PSNR/SSIM lost in all four matched trials. Only revisit after improved initialization, independent evaluation, longer convergence or population-policy evidence establishes a plausible new hypothesis. Test meaningful nonzero coefficients, view-direction chain rule, clamp semantics, population edits, optimizer remap and checkpoint recovery. Do not infer a higher degree is useful simply because SH1 is mathematically correct.

### K. Training-to-rendering and deployment

When a useful reconstruction exists, test serialization and import compatibility with the selected forward renderer: position, quaternion convention, scale activation, opacity, SH coefficients, camera and color handling. Compare rendered views, loading latency, first frame, memory and application boundaries. Do not claim general application deployment from a private wheel smoke test. Keep the original forward package and production mesh unchanged. Only compare mesh and Gaussian outputs under a genuinely common evaluation protocol; the separate 37-view triangle study does not qualify Gaussian training.

### L. Alternative architecture / precision

GPU population optimization, mixed precision, multi-view batches, compiled Adam, native rewrites and cross-device/mobile work remain conditional. Investigate only when measured bottlenecks or structural constraints justify them. Use a bounded prototype, independent gradient/quality contract, equal-work comparison and resource evidence. Preserve float32 and original runtime as controls. Defer when the limiting issue is reconstruction methodology.

## Adaptive routing

- Correctness failure: stop performance acceptance; isolate, repair minimally or reject.
- Unreliable evaluation or camera mismatch: prioritize A/B before quality claims.
- Poor reconstruction despite correct geometry: prioritize C/E and compare equal budgets.
- Edit events disrupt convergence or diverge under tiny perturbations: prioritize D; revisit cache only after independent validation.
- Recovery violation: prioritize G before expanding state complexity.
- Resource bottleneck: prioritize F with smaller controlled stages; no cap increases.
- Valid quality but expensive complete steps: prioritize H based on measured cost.
- Practical quality established: prioritize K and final qualification.
- Two negative tests of the same mechanism: require materially different evidence before continuing.

Use a 0–5 qualitative decision rubric: expected time-to-quality 25%, reconstruction benefit 25%, evidence strength 15%, scale/memory 15%, prerequisite importance 10%, feasibility 10%. Correctness and safety are hard gates, not points. Record the top three choices and reason for overrides.

## Final qualification, 316–320

Freeze the strongest supported source, which may still be Phase 260. Independently test relevant gradient, population, rollback, checkpoint and forward regressions. Compare matched real-scene quality against the selected frozen control, separating legacy development protocol from newly validated evaluation. Report fixed-step and fixed-time quality, predeclared threshold attainment (observed sample upper bounds), resource envelope and uncertainty. Retain original failed attempts. Validate longer continuation at accepted scales and report unsupported determinism guarantees. Private packaging/import qualification is optional where technically justified; actual installed native smoke required for a package claim.

Deliver individual reports with actual phase titles, `EXPERIMENT_LEDGER.md`, `ADAPTIVE_TRAINING_DECISION_LEDGER.json`, pinned evaluation manifests, source/dependency and worker checksums, original failures, independent audits, reproduction commands and consolidated `SPLAT_APPLE_PHASE291_320_ADAPTIVE_RECONSTRUCTION_ENGINEERING_REPORT.md`. Prepare project-status/index updates separately from runtime code. Report all objective dispositions (accepted/rejected/deferred/blocked/incomplete), exact selected runtime, evidence commit, actual fresh/resumed/failed counts, numerical errors, quality, timings, scale, resource readings, recovery and release limits.

Phase 320 is the stop. Recommend the next roadmap; do not automatically initiate it. Production defaults, PR #1, PR #6 and the approved mesh remain protected.
