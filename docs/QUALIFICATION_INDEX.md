# Qualification index

This index begins with the recovered Phase 36–40 campaign and includes historical coverage through Phase 260 and selected later experimental gates. The source link identifies the candidate or a representative archived checkout. Individual worker manifests may pin narrower source and dependency identities. Evidence links use full Git commits.

## Evidence coverage

A complete published campaign archive for Phases 1–35 and complete machine-readable results for every early trial were not located. Reports can refer to local artifacts or terminal transcripts. This index only links to files verified in GitHub history. See [project status](PROJECT_STATUS.md) and the [branch registry](BRANCH_REGISTRY.md).

## Phases 36–40 — Recovered geometry and CPP-compatibility evidence

The historical M4 campaign examined geometry, coverage and compatibility across selected workloads. The published subset retains the original manifest and 16 historical text files. The original 547 artifact records were verified locally. Raw worker outputs, restricted inputs and large numerical artifacts remain local. This is partial historical evidence, and some experiments need assets and source that are outside the published subset.

[Recovery and provenance](https://github.com/KingdomDesignsConsulting/splat-apple/blob/8241b9e3bf793e81186448f9014dca589cf08acb/Testing/mlx3d_rasterizer_experiment/qualification_evidence/phase36_40/RECOVERY.md) · [Engineering report](https://github.com/KingdomDesignsConsulting/splat-apple/blob/8241b9e3bf793e81186448f9014dca589cf08acb/Testing/mlx3d_rasterizer_experiment/qualification_evidence/phase36_40/deliverables/ENGINEERING_REPORT.md) · [Artifact inventory](https://github.com/KingdomDesignsConsulting/splat-apple/blob/8241b9e3bf793e81186448f9014dca589cf08acb/Testing/mlx3d_rasterizer_experiment/qualification_evidence/phase36_40/ARTIFACT_INVENTORY.tsv) · [Original manifest](https://github.com/KingdomDesignsConsulting/splat-apple/blob/8241b9e3bf793e81186448f9014dca589cf08acb/Testing/mlx3d_rasterizer_experiment/qualification_evidence/phase36_40/artifact_manifest.json)

## Phases 41–61 — CPP compatibility, persistent rendering and stable sort

Branch: feature/cpp-compat-renderer. Source: [5dbbf0d](https://github.com/KingdomDesignsConsulting/splat-apple/commit/5dbbf0d3e41ba732d57fe4c9cb322eec5c1f3f33). Evidence: [c0b1d84](https://github.com/KingdomDesignsConsulting/splat-apple/commit/c0b1d845ae7a5abb17c09fdeec9133f03f8f9344).

[Engineering report](https://github.com/KingdomDesignsConsulting/splat-apple/blob/c0b1d845ae7a5abb17c09fdeec9133f03f8f9344/Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration/EXPERIMENT_LEDGER.md) · [Qualification decision](https://github.com/KingdomDesignsConsulting/splat-apple/blob/c0b1d845ae7a5abb17c09fdeec9133f03f8f9344/Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration/INTEGRATION_REVIEW.md) · [Reproduction](https://github.com/KingdomDesignsConsulting/splat-apple/blob/c0b1d845ae7a5abb17c09fdeec9133f03f8f9344/Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration/bench_phase42_staged_matrix.py)

Validated the staged pipeline and stable radix integration, with independent legacy routes. A complete per-phase audit is unavailable in this index.

## Phases 62–80 — Capacity policy, prewarming and reuse

Branch: feature/cpp-compat-renderer. Source: [8c9ae80](https://github.com/KingdomDesignsConsulting/splat-apple/commit/8c9ae804490bd3cbfb637022efd719f4acbccbff). Evidence: [c0b1d84](https://github.com/KingdomDesignsConsulting/splat-apple/commit/c0b1d845ae7a5abb17c09fdeec9133f03f8f9344).

[Engineering report](https://github.com/KingdomDesignsConsulting/splat-apple/blob/c0b1d845ae7a5abb17c09fdeec9133f03f8f9344/Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration/EXPERIMENT_LEDGER.md) · [Reproduction](https://github.com/KingdomDesignsConsulting/splat-apple/blob/c0b1d845ae7a5abb17c09fdeec9133f03f8f9344/Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration/bench_phase69_guarded_reserve.py)

Retained guarded capacity and prewarm controls as experiments. The source link is one runner snapshot. The ledger records multiple revisions and memory tradeoffs.

## Phases 81–89 — Sentinel-safe last pass and instance-local routing

Branch: feature/cpp-compat-renderer. Source: [286afe6](https://github.com/KingdomDesignsConsulting/splat-apple/commit/286afe64bf511cecdfcc1c87238d92db2893a7b2). Evidence: [ecbf90b](https://github.com/KingdomDesignsConsulting/splat-apple/commit/ecbf90bfbd99c43c462687737824b9335157afe0).

[Engineering report](https://github.com/KingdomDesignsConsulting/splat-apple/blob/ecbf90bfbd99c43c462687737824b9335157afe0/Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration/EXPERIMENT_LEDGER.md) · [Qualification decision](https://github.com/KingdomDesignsConsulting/splat-apple/blob/ecbf90bfbd99c43c462687737824b9335157afe0/Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration/PHASE85_FINAL3_REPORT.md) · [Reproduction](https://github.com/KingdomDesignsConsulting/splat-apple/blob/ecbf90bfbd99c43c462687737824b9335157afe0/Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration/bench_phase89_instance_selective.py)

Validated a stable three-category final pass and instance-local routing for selected workloads. Preserved default dispatch. The startup outlier required follow-up.

## Phases 90–118 — Cold start, scatter width and fallback validation

Branch: feature/cpp-compat-renderer. Source: [f645298](https://github.com/KingdomDesignsConsulting/splat-apple/commit/f64529829575a486146957a329640e4b9b4cc137). Evidence: [f645298](https://github.com/KingdomDesignsConsulting/splat-apple/commit/f64529829575a486146957a329640e4b9b4cc137).

[Engineering report](https://github.com/KingdomDesignsConsulting/splat-apple/blob/f64529829575a486146957a329640e4b9b4cc137/Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration/EXPERIMENT_LEDGER.md) · [Qualification decision](https://github.com/KingdomDesignsConsulting/splat-apple/blob/f64529829575a486146957a329640e4b9b4cc137/Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration/PHASE118_QUALIFICATION_DECISION.md) · [Reproduction in consolidated archive](https://github.com/KingdomDesignsConsulting/splat-apple/blob/a287d22c1422a2fa75a2fa5c471cc3a33c0cbf11/Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration/RENDERER_QUALIFICATION_GUIDE.md)

Retained guarded scatter512 as an opt-in candidate. Multiple alternatives were rejected after controlled comparisons. High-resolution timings were order-sensitive, and trials used multiple source pins.

## Phases 119–127 — API contracts, legacy isolation and original forward release

Branch: feature/cpp-compat-renderer. Source: [0063302](https://github.com/KingdomDesignsConsulting/splat-apple/commit/006330276a6e6737cea22f7bdd2ce5e21c2286e8). Evidence: [0063302](https://github.com/KingdomDesignsConsulting/splat-apple/commit/006330276a6e6737cea22f7bdd2ce5e21c2286e8).

[Engineering report](https://github.com/KingdomDesignsConsulting/splat-apple/blob/006330276a6e6737cea22f7bdd2ce5e21c2286e8/Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration/PHASE127_RELEASE_CANDIDATE_AUDIT.md) · [Qualification decision](https://github.com/KingdomDesignsConsulting/splat-apple/blob/006330276a6e6737cea22f7bdd2ce5e21c2286e8/Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration/PHASE126_FINAL_RELEASE_DECISION.md) · [Machine-readable evidence](https://github.com/KingdomDesignsConsulting/splat-apple/blob/006330276a6e6737cea22f7bdd2ce5e21c2286e8/Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration/phase127_release_audit_1.json) · [Reproduction](https://github.com/KingdomDesignsConsulting/splat-apple/blob/006330276a6e6737cea22f7bdd2ce5e21c2286e8/Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration/MLX3D_REPRODUCIBLE_INSTALL.md)

Confirmed source guards, isolated setup and independent legacy execution. The original release disposition remained conditional and forward-only.

## Phases 128–137 — Host camera, startup, memory and scheduling

Branch: experiment/m4-renderer-perf-adaptive-2026-11. Source: [c32ce63](https://github.com/KingdomDesignsConsulting/splat-apple/commit/c32ce63f45901fb6a1621452a9ab831fb90394a2). Evidence: [c32ce63](https://github.com/KingdomDesignsConsulting/splat-apple/commit/c32ce63f45901fb6a1621452a9ab831fb90394a2).

[Engineering report](https://github.com/KingdomDesignsConsulting/splat-apple/blob/c32ce63f45901fb6a1621452a9ab831fb90394a2/Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration/SPLAT_APPLE_OVERNIGHT_ENGINEERING_REPORT.md) · [Qualification decision](https://github.com/KingdomDesignsConsulting/splat-apple/blob/c32ce63f45901fb6a1621452a9ab831fb90394a2/Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration/PHASE137_ADAPTIVE_SCHEDULING_DECISION.md) · [Machine-readable evidence](https://github.com/KingdomDesignsConsulting/splat-apple/blob/c32ce63f45901fb6a1621452a9ab831fb90394a2/Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration/qualification_evidence/overnight/phase127_137_overnight_2.json) · [Reproduction](https://github.com/KingdomDesignsConsulting/splat-apple/blob/c32ce63f45901fb6a1621452a9ab831fb90394a2/Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration/RENDERER_QUALIFICATION_GUIDE.md)

Retained run-specific timings, memory and qualification evidence. Adaptive scheduling remained scoped. The overnight campaign used multiple source snapshots.

## Phases 128 follow-up — Standalone camera validation

Branch: experiment/m4-host-camera-validation. Source: [b41c45f](https://github.com/KingdomDesignsConsulting/splat-apple/commit/b41c45f258c8c300c46e9f3c652092aa844b56c7). Evidence: [b41c45f](https://github.com/KingdomDesignsConsulting/splat-apple/commit/b41c45f258c8c300c46e9f3c652092aa844b56c7).

[Engineering report](https://github.com/KingdomDesignsConsulting/splat-apple/blob/b41c45f258c8c300c46e9f3c652092aa844b56c7/Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration/PHASE128_HOST_CAMERA_QUALIFICATION.md) · [Machine-readable evidence](https://github.com/KingdomDesignsConsulting/splat-apple/blob/b41c45f258c8c300c46e9f3c652092aa844b56c7/Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration/qualification_evidence/phase128_host_camera/phase128_host_camera_1.json) · [Reproduction](https://github.com/KingdomDesignsConsulting/splat-apple/blob/b41c45f258c8c300c46e9f3c652092aa844b56c7/Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration/RENDERER_QUALIFICATION_GUIDE.md)

Accepted the separate host adapter candidate in the 65-contract and paired M4 matrix.

## Phases 138–139 — Process-isolated memory and independent review

Branch: experiment/m4-phase139-memory-review. Source: [2d4f9d7](https://github.com/KingdomDesignsConsulting/splat-apple/commit/2d4f9d7702af4820ec363c215399f19ae138d765). Evidence: [c32eaeb](https://github.com/KingdomDesignsConsulting/splat-apple/commit/c32eaeb521deb7fe3c89c5c2afe23475b3729ef1).

[Engineering report](https://github.com/KingdomDesignsConsulting/splat-apple/blob/c32eaeb521deb7fe3c89c5c2afe23475b3729ef1/Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration/EXPERIMENT_LEDGER.md) · [Qualification decision](https://github.com/KingdomDesignsConsulting/splat-apple/blob/c32eaeb521deb7fe3c89c5c2afe23475b3729ef1/Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration/PHASE138_MODE_ISOLATED_MEMORY_PLAN.md) · [Reproduction](https://github.com/KingdomDesignsConsulting/splat-apple/blob/c32eaeb521deb7fe3c89c5c2afe23475b3729ef1/Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration/analyze_phase138_mode_isolated_memory.py)

The review branch records physical M4 results and keeps the independent analysis. The separate resumable-gate branch adds checkpoints and GPU gating. Some original physical-run artifacts are referenced in the ledger and were not independently located here.

## Phases 140–143 — Density and selective adaptive routing

Branch: experiment/m4-phase140-density-memory. Source: [0e13dbe](https://github.com/KingdomDesignsConsulting/splat-apple/commit/0e13dbe78d5e94219e5e43bf1c844f0a0165458a). Evidence: [e989bcf](https://github.com/KingdomDesignsConsulting/splat-apple/commit/e989bcffb8fdb86e4ae321b25bed27d3447ea293).

[Engineering report](https://github.com/KingdomDesignsConsulting/splat-apple/blob/e989bcffb8fdb86e4ae321b25bed27d3447ea293/Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration/PHASE140_143_COMBINED_ENGINEERING_REPORT.md) · [Qualification decision](https://github.com/KingdomDesignsConsulting/splat-apple/blob/e989bcffb8fdb86e4ae321b25bed27d3447ea293/Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration/PHASE140_143_CONTINUATION_RESULT.md) · [Machine-readable evidence](https://github.com/KingdomDesignsConsulting/splat-apple/blob/e989bcffb8fdb86e4ae321b25bed27d3447ea293/Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration/qualification_evidence/phase140/phase143_completed/phase143_comparison.json) · [Reproduction](https://github.com/KingdomDesignsConsulting/splat-apple/blob/e989bcffb8fdb86e4ae321b25bed27d3447ea293/Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration/RENDERER_QUALIFICATION_GUIDE.md)

Accepted narrow scatter512 selection for the studied workloads. Rejected automatic active sizing promotion.

## Phases 144–145 — First-frame cache and release integration audit

Branch: experiment/m4-phase144-cold-cache-audit. Source: [cd0fd1a](https://github.com/KingdomDesignsConsulting/splat-apple/commit/cd0fd1a8277711d1c8654eb9b4fa6391279735f7). Evidence: [4735312](https://github.com/KingdomDesignsConsulting/splat-apple/commit/4735312fdecaef4781e409985b35029ee5eeb857).

[Engineering report](https://github.com/KingdomDesignsConsulting/splat-apple/blob/4735312fdecaef4781e409985b35029ee5eeb857/Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration/PHASE144_FIRST_FRAME_CACHE_FINDINGS.md) · [Qualification decision](https://github.com/KingdomDesignsConsulting/splat-apple/blob/4735312fdecaef4781e409985b35029ee5eeb857/Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration/PHASE145_FINAL_INTEGRATION_DECISION.md) · [Machine-readable evidence](https://github.com/KingdomDesignsConsulting/splat-apple/blob/4735312fdecaef4781e409985b35029ee5eeb857/Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration/qualification_evidence/phase144_145/phase145_final_audit_2.json) · [Reproduction](https://github.com/KingdomDesignsConsulting/splat-apple/blob/4735312fdecaef4781e409985b35029ee5eeb857/Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration/PHASE144_FIRST_FRAME_CACHE_AUDIT_PLAN.md)

Retained reset as a transition-only prototype. The original release stayed conditional. The final audit reused source-matched evidence for legacy execution.

## Phases 146 — Reserve guard and corrected CPU aggregation

Branch: experiment/m4-phase146-reserve-transition-guard. Source: [f0c2c95](https://github.com/KingdomDesignsConsulting/splat-apple/commit/f0c2c9519219de5630e2b3d113de731238060ada). Evidence: [d32456f](https://github.com/KingdomDesignsConsulting/splat-apple/commit/d32456f88924feb0f365376948d4ebf91e799f35).

[Engineering report](https://github.com/KingdomDesignsConsulting/splat-apple/blob/d32456f88924feb0f365376948d4ebf91e799f35/Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration/PHASE146_RECOVERED_QUALIFICATION.md) · [Machine-readable evidence in consolidated archive](https://github.com/KingdomDesignsConsulting/splat-apple/blob/a287d22c1422a2fa75a2fa5c471cc3a33c0cbf11/Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration/qualification_evidence/phase146_147/phase146_guard_1.json) · [Reproduction](https://github.com/KingdomDesignsConsulting/splat-apple/blob/d32456f88924feb0f365376948d4ebf91e799f35/Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration/PHASE146_RESERVE_GUARD_PLAN.md)

Preserved the original aggregate FAIL and reported a corrected scoped PASS from existing GPU workers. The later consolidated GitHub snapshot includes a corrected PASS record. [Corrected machine-readable audit](https://github.com/KingdomDesignsConsulting/splat-apple/blob/a287d22c1422a2fa75a2fa5c471cc3a33c0cbf11/Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration/qualification_evidence/phase146_147/phase146_guard_reaggregated_1.json)

## Phases 147–155 — Boundary and sort experiments, then integrated forward qualification

Branch: experiment/m4-phase150-integrated. Source: [c9e7c1a](https://github.com/KingdomDesignsConsulting/splat-apple/commit/c9e7c1aaa024260b423a4203ffbaf91d90d3294d). Evidence: [c9e7c1a](https://github.com/KingdomDesignsConsulting/splat-apple/commit/c9e7c1aaa024260b423a4203ffbaf91d90d3294d).

[Engineering report](https://github.com/KingdomDesignsConsulting/splat-apple/blob/c9e7c1aaa024260b423a4203ffbaf91d90d3294d/Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration/SPLAT_APPLE_PHASE147_155_ENGINEERING_REPORT.md) · [Qualification decision](https://github.com/KingdomDesignsConsulting/splat-apple/blob/c9e7c1aaa024260b423a4203ffbaf91d90d3294d/Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration/PHASE155_FINAL_INTEGRATION_AND_RELEASE_DECISION.md) · [Machine-readable evidence](https://github.com/KingdomDesignsConsulting/splat-apple/blob/c9e7c1aaa024260b423a4203ffbaf91d90d3294d/Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration/qualification_evidence/phase147_155/phase155_audit_1.json) · [Reproduction](https://github.com/KingdomDesignsConsulting/splat-apple/blob/c9e7c1aaa024260b423a4203ffbaf91d90d3294d/Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration/PHASE147_BOUNDARY_AUDIT_PLAN.md)

Qualified the exact opt-in M4 candidate, including fresh contract and policy checks. Kept the existing release disposition and defaults.

## Phases 156–163 — Fallback, rank8 and lifecycle

Branch: experiment/m4-phase156-fallback-regression. Source: [b2fae3f](https://github.com/KingdomDesignsConsulting/splat-apple/commit/b2fae3f2baf04f81f0db697b294b4ad3f99c3eb7). Evidence: [b2fae3f](https://github.com/KingdomDesignsConsulting/splat-apple/commit/b2fae3f2baf04f81f0db697b294b4ad3f99c3eb7).

[Engineering report](https://github.com/KingdomDesignsConsulting/splat-apple/blob/b2fae3f2baf04f81f0db697b294b4ad3f99c3eb7/Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration/SPLAT_APPLE_PHASE156_163_ENGINEERING_REPORT.md) · [Qualification decision](https://github.com/KingdomDesignsConsulting/splat-apple/blob/b2fae3f2baf04f81f0db697b294b4ad3f99c3eb7/Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration/PHASE163_FINAL_PERFORMANCE_AND_MEMORY_QUALIFICATION.md) · [Machine-readable evidence](https://github.com/KingdomDesignsConsulting/splat-apple/blob/b2fae3f2baf04f81f0db697b294b4ad3f99c3eb7/Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration/qualification_evidence/phase156_163/phase163_audit_1.json) · [Reproduction](https://github.com/KingdomDesignsConsulting/splat-apple/blob/b2fae3f2baf04f81f0db697b294b4ad3f99c3eb7/Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration/run_phase156_163.sh)

Preserved the distinct lifecycle and scoped rank8 evidence. Later forward reviews excluded rank8 from the recommended candidate.

## Phases 164–170 — Dense fallback, real scenes, scale and local forward wheel

Branch: experiment/m4-phase164-dense-fallback. Source: [2911792](https://github.com/KingdomDesignsConsulting/splat-apple/commit/2911792789b7b8480ac18877494980b08bfe9386). Evidence: [2911792](https://github.com/KingdomDesignsConsulting/splat-apple/commit/2911792789b7b8480ac18877494980b08bfe9386).

[Engineering report](https://github.com/KingdomDesignsConsulting/splat-apple/blob/2911792789b7b8480ac18877494980b08bfe9386/Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration/SPLAT_APPLE_PHASE164_170_ENGINEERING_REPORT.md) · [Qualification decision](https://github.com/KingdomDesignsConsulting/splat-apple/blob/2911792789b7b8480ac18877494980b08bfe9386/Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration/PHASE170_FINAL_FORWARD_RENDERER_RELEASE_DECISION.md) · [Machine-readable evidence](https://github.com/KingdomDesignsConsulting/splat-apple/blob/2911792789b7b8480ac18877494980b08bfe9386/Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration/qualification_evidence/phase164_170/phase170_audit_1.json) · [Reproduction](https://github.com/KingdomDesignsConsulting/splat-apple/blob/2911792789b7b8480ac18877494980b08bfe9386/Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration/run_phase164_170.sh)

Qualified a local forward wheel and selected M4 workloads. Retained the dense QHD regression and excluded rank8 from the chosen path.

## Phases 171–180 — Workload budgeting, replay and architecture

Branch: experiment/m4-phase171-workload-budgeting. Source: [1d08a06](https://github.com/KingdomDesignsConsulting/splat-apple/commit/1d08a06d673ff13d0d04efc9772b82c00a3b0b68). Evidence: [1d08a06](https://github.com/KingdomDesignsConsulting/splat-apple/commit/1d08a06d673ff13d0d04efc9772b82c00a3b0b68).

[Engineering report](https://github.com/KingdomDesignsConsulting/splat-apple/blob/1d08a06d673ff13d0d04efc9772b82c00a3b0b68/Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration/SPLAT_APPLE_PHASE171_180_ARCHITECTURAL_ENGINEERING_REPORT.md) · [Qualification decision](https://github.com/KingdomDesignsConsulting/splat-apple/blob/1d08a06d673ff13d0d04efc9772b82c00a3b0b68/Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration/PHASE180_ARCHITECTURAL_INTEGRATION_AND_QUALIFICATION.md) · [Machine-readable evidence](https://github.com/KingdomDesignsConsulting/splat-apple/blob/1d08a06d673ff13d0d04efc9772b82c00a3b0b68/Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration/qualification_evidence/phase171_180/phase180_audit_1.json) · [Reproduction](https://github.com/KingdomDesignsConsulting/splat-apple/blob/1d08a06d673ff13d0d04efc9772b82c00a3b0b68/Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration/RENDERER_QUALIFICATION_GUIDE.md)

Qualified measured opt-in budget and replay tools. Culling and hierarchy remained experiments.

## Phases 181–182 — Matched allocator history and dense QHD preflight

Branch: experiment/m4-phase182-capacity-preflight. Source: [fd00846](https://github.com/KingdomDesignsConsulting/splat-apple/commit/fd00846150fc9f2f28075c0272f7a48aac65266f). Evidence: [fd00846](https://github.com/KingdomDesignsConsulting/splat-apple/commit/fd00846150fc9f2f28075c0272f7a48aac65266f).

[Engineering report](https://github.com/KingdomDesignsConsulting/splat-apple/blob/fd00846150fc9f2f28075c0272f7a48aac65266f/Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration/PHASE182_DENSE_QHD_CAPACITY_PREFLIGHT.md) · [Qualification decision](https://github.com/KingdomDesignsConsulting/splat-apple/blob/fd00846150fc9f2f28075c0272f7a48aac65266f/Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration/PHASE181_DENSE_QHD_MATCHED_CAPACITY.md) · [Machine-readable evidence](https://github.com/KingdomDesignsConsulting/splat-apple/blob/fd00846150fc9f2f28075c0272f7a48aac65266f/Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration/qualification_evidence/phase182/phase182_audit_1.json) · [Reproduction](https://github.com/KingdomDesignsConsulting/splat-apple/blob/fd00846150fc9f2f28075c0272f7a48aac65266f/Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration/RENDERER_QUALIFICATION_GUIDE.md)

Isolated the first-frame retry and avoided it with cache retained and bitwise RGB in the studied cases. Longer-session promotion remained open.

## Phases 183–190 — Extended lifecycle, exact culling and final forward decision

Branch: experiment/m4-phase183-preflight-lifecycle. Source: [e5426bb](https://github.com/KingdomDesignsConsulting/splat-apple/commit/e5426bb7ab38caff4b40f518e70bad8b5538788c). Evidence: [e5426bb](https://github.com/KingdomDesignsConsulting/splat-apple/commit/e5426bb7ab38caff4b40f518e70bad8b5538788c).

[Engineering report](https://github.com/KingdomDesignsConsulting/splat-apple/blob/e5426bb7ab38caff4b40f518e70bad8b5538788c/Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration/SPLAT_APPLE_PHASE183_190_ENGINEERING_REPORT.md) · [Qualification decision](https://github.com/KingdomDesignsConsulting/splat-apple/blob/e5426bb7ab38caff4b40f518e70bad8b5538788c/Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration/PHASE190_FINAL_ARCHITECTURAL_QUALIFICATION.md) · [Machine-readable evidence](https://github.com/KingdomDesignsConsulting/splat-apple/blob/e5426bb7ab38caff4b40f518e70bad8b5538788c/Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration/qualification_evidence/phase190/phase190_contracts_1_audit.json) · [Reproduction](https://github.com/KingdomDesignsConsulting/splat-apple/blob/e5426bb7ab38caff4b40f518e70bad8b5538788c/Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration/RENDERER_QUALIFICATION_GUIDE.md)

Retained Phase 155. Rejected bounded count reduction as a performance replacement and exact hierarchy integration on observed end-to-end costs. Preflight helped the first transition and cost more over the tested lifecycle.

## Phases 191–200 — Differentiable rendering and fixed-population recovery

Branch: experiment/m4-phase191-differentiable-training. Source: [a1ad058](https://github.com/KingdomDesignsConsulting/splat-apple/commit/a1ad058ba912056b1f15414ac1243494d71dd356). Evidence: [a1ad058](https://github.com/KingdomDesignsConsulting/splat-apple/commit/a1ad058ba912056b1f15414ac1243494d71dd356).

[Engineering report](https://github.com/KingdomDesignsConsulting/splat-apple/blob/a1ad058ba912056b1f15414ac1243494d71dd356/Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration/SPLAT_APPLE_PHASE191_200_DIFFERENTIABLE_TRAINING_ENGINEERING_REPORT.md) · [Qualification decision](https://github.com/KingdomDesignsConsulting/splat-apple/blob/a1ad058ba912056b1f15414ac1243494d71dd356/Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration/PHASE200_FINAL_TRAINING_QUALIFICATION.md) · [Machine-readable evidence](https://github.com/KingdomDesignsConsulting/splat-apple/blob/a1ad058ba912056b1f15414ac1243494d71dd356/Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration/qualification_evidence/phase191_200/audit200.json) · [Reproduction](https://github.com/KingdomDesignsConsulting/splat-apple/blob/a1ad058ba912056b1f15414ac1243494d71dd356/Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration/EXPERIMENTAL_TRAINING.md)

Qualified bounded gradients, matched control comparisons and checkpoint recovery on small fixtures. Long convergence, full-resolution reconstruction and production training remained open.

## Phases 201–230 — Adaptive fixed-population SH0 training

Branch: experiment/m4-phase201-adaptive-training. Source: [2aed0f9](https://github.com/KingdomDesignsConsulting/splat-apple/commit/2aed0f9d5977ec06f3000fa606b9ffd6970b0906). Evidence: [543c2c1](https://github.com/KingdomDesignsConsulting/splat-apple/commit/543c2c1698e558f93693e7033cae28abcce5ee32).

[Engineering report](https://github.com/KingdomDesignsConsulting/splat-apple/blob/543c2c1698e558f93693e7033cae28abcce5ee32/Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration/SPLAT_APPLE_PHASE201_230_ADAPTIVE_TRAINING_ENGINEERING_REPORT.md) · [Qualification decision](https://github.com/KingdomDesignsConsulting/splat-apple/blob/543c2c1698e558f93693e7033cae28abcce5ee32/Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration/PHASE230_FINAL_ADAPTIVE_TRAINING_QUALIFICATION.md) · [Machine-readable evidence](https://github.com/KingdomDesignsConsulting/splat-apple/blob/543c2c1698e558f93693e7033cae28abcce5ee32/Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration/qualification_evidence/phase201_230/phase226_integrated_1_audited.json) · [Reproduction](https://github.com/KingdomDesignsConsulting/splat-apple/blob/543c2c1698e558f93693e7033cae28abcce5ee32/Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration/ADAPTIVE_TRAINING_QUALIFICATION_GUIDE.md)

Qualified opt-in fixed-population SH0, overlap budgeting and private package recovery. Dynamic integration and higher-order SH were deferred.

## Phases 231–260 — Dynamic practical SH0, recovery and cached targets

Branch: experiment/m4-phase231-practical-training. Source: [a287d22](https://github.com/KingdomDesignsConsulting/splat-apple/commit/a287d22c1422a2fa75a2fa5c471cc3a33c0cbf11). Evidence: [a287d22](https://github.com/KingdomDesignsConsulting/splat-apple/commit/a287d22c1422a2fa75a2fa5c471cc3a33c0cbf11).

[Engineering report](https://github.com/KingdomDesignsConsulting/splat-apple/blob/a287d22c1422a2fa75a2fa5c471cc3a33c0cbf11/Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration/SPLAT_APPLE_PHASE231_260_ADAPTIVE_PRACTICAL_TRAINING_REPORT.md) · [Qualification decision](https://github.com/KingdomDesignsConsulting/splat-apple/blob/a287d22c1422a2fa75a2fa5c471cc3a33c0cbf11/Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration/PHASE260_FINAL_PRACTICAL_TRAINING_QUALIFICATION.md) · [Machine-readable evidence](https://github.com/KingdomDesignsConsulting/splat-apple/blob/a287d22c1422a2fa75a2fa5c471cc3a33c0cbf11/Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration/qualification_evidence/phase231_260/phase258_practical_1_audited.json) · [Reproduction](https://github.com/KingdomDesignsConsulting/splat-apple/blob/a287d22c1422a2fa75a2fa5c471cc3a33c0cbf11/Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration/PRACTICAL_TRAINING_QUALIFICATION_GUIDE.md)

Qualified bounded clone, split and prune and version-two recovery. The population source at 4012b42 predates the separate cache study. The qualified dynamic trainer and the Phase 259 private wheel use the frozen Phase 230 training objective. Phase 237 qualified cached-target loss separately in fixed-population runs. Combined cached-target loss and dynamic-population training have yet to receive integrated qualification. The matched 37-view comparison and production training remained open. [Phase 237 cache experiment](https://github.com/KingdomDesignsConsulting/splat-apple/blob/a287d22c1422a2fa75a2fa5c471cc3a33c0cbf11/Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration/PHASE237_REAL_SCENE_TARGET_CACHE.md) · [Phase 256 dynamic trainer](https://github.com/KingdomDesignsConsulting/splat-apple/blob/a287d22c1422a2fa75a2fa5c471cc3a33c0cbf11/Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration/PHASE256_INTEGRATED_PRACTICAL_TRAINING_CANDIDATE.md) · [Phase 259 private wheel](https://github.com/KingdomDesignsConsulting/splat-apple/blob/a287d22c1422a2fa75a2fa5c471cc3a33c0cbf11/Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration/PHASE259_TRAINING_PACKAGE_AND_DEPLOYMENT.md)

## Project-wide records

[Renderer experiment ledger](https://github.com/KingdomDesignsConsulting/splat-apple/blob/a287d22c1422a2fa75a2fa5c471cc3a33c0cbf11/Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration/EXPERIMENT_LEDGER.md) · [Training decision ledger](https://github.com/KingdomDesignsConsulting/splat-apple/blob/a287d22c1422a2fa75a2fa5c471cc3a33c0cbf11/Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration/ADAPTIVE_TRAINING_DECISION_LEDGER.json) · [Phase 260 integrity manifest](https://github.com/KingdomDesignsConsulting/splat-apple/blob/a287d22c1422a2fa75a2fa5c471cc3a33c0cbf11/Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration/qualification_evidence/phase231_260/SHA256SUMS)

## Experimental M4 workflow through Phase 450

[Phase 403 sustained Kitchen](https://github.com/KingdomDesignsConsulting/splat-apple/blob/86ce50cd1d8b872afd10a8d7b4f3c6fd729f115c/Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration/phase291_320/PHASE403_KITCHEN_SUSTAINED_TILES_RESULTS.md) passed exact cold recovery and the instrumented clock gate on seed 20402. [Phase 404 private package](https://github.com/KingdomDesignsConsulting/splat-apple/blob/86ce50cd1d8b872afd10a8d7b4f3c6fd729f115c/Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration/phase291_320/PHASE404_SUBGROUP_TILES_WHEEL_RESULTS.md) passed isolated CPU qualification. Phase 405 qualified the private opt-in 0.5.0.dev404 subgroup trainer for installed M4 Room continuation from step 117 to 241, five-field PLY and corrected preview. Phase 390 remains the installed compact-loss control. [Phase 405 scope and evidence](https://github.com/KingdomDesignsConsulting/splat-apple/blob/86ce50cd1d8b872afd10a8d7b4f3c6fd729f115c/Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration/phase291_320/PHASE405_INSTALLED_SUBGROUP_TILES_RESULTS.md). Production defaults and releases remain unchanged.

Phase 406 passed a fresh installed Kitchen run on seed 20403. The opt-in subgroup trainer used its candidate kernel in all 600 backward calls and matched the complete step-600 checkpoint from all six Phase 393 controls. [Phase 406 evidence](https://github.com/KingdomDesignsConsulting/splat-apple/blob/da53097c89c8ea9d0c92d25ee16b344c90fd9cac/Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration/phase291_320/PHASE406_INSTALLED_KITCHEN_RESULTS.md).

Phases 407–411 identified loss and image VJP as the leading cost and qualified an experimental 11-tap forward filter on four fixed M4 states. Median paired complete-step time fell 20.87% to 30.06% with exact checkpoints. [Phases 407–408](https://github.com/KingdomDesignsConsulting/splat-apple/blob/2344e1fcbcd870476a43f41a70be7552e7472a39/Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration/phase291_320/PHASE407_408_SUBGROUP_PROFILE_RESULTS.md), [409](https://github.com/KingdomDesignsConsulting/splat-apple/blob/2344e1fcbcd870476a43f41a70be7552e7472a39/Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration/phase291_320/PHASE409_FIXED_FILTER_RESULTS.md) and [410–411](https://github.com/KingdomDesignsConsulting/splat-apple/blob/2344e1fcbcd870476a43f41a70be7552e7472a39/Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration/phase291_320/PHASE410_411_FILTER_COST_RESULTS.md).

Phases 412–416 qualified the opt-in fixed forward filter on M4. The median paired instrumented training interval fell 19.30% on prepared Kitchen seed 20402. Private 0.5.0.dev414 reproduced Room recovery, export and preview and the complete fresh Kitchen seed 20403 checkpoint. Installed checks establish parity only. [412](https://github.com/KingdomDesignsConsulting/splat-apple/blob/4e790538ff93898a595be822d257589ae0025357/Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration/phase291_320/PHASE412_KITCHEN_SUSTAINED_FILTER_RESULTS.md) · [413](https://github.com/KingdomDesignsConsulting/splat-apple/blob/4e790538ff93898a595be822d257589ae0025357/Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration/phase291_320/PHASE413_ROOM_FILTER_RESULTS.md) · [414](https://github.com/KingdomDesignsConsulting/splat-apple/blob/4e790538ff93898a595be822d257589ae0025357/Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration/phase291_320/PHASE414_FIXED_FILTER_WHEEL_RESULTS.md) · [415](https://github.com/KingdomDesignsConsulting/splat-apple/blob/4e790538ff93898a595be822d257589ae0025357/Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration/phase291_320/PHASE415_INSTALLED_FIXED_FILTER_RESULTS.md) · [416](https://github.com/KingdomDesignsConsulting/splat-apple/blob/4e790538ff93898a595be822d257589ae0025357/Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration/phase291_320/PHASE416_INSTALLED_KITCHEN_FILTER_RESULTS.md)

### Phases 417–450

Phases 417–450 closed with the private dev414 package unchanged. The two-bank tile change missed its cost target. The new filter gradient passed four fixed-state tests and exact Kitchen and Room recovery. The sustained comparison and both Kitchen time-to-quality comparisons exceeded their timing spread limits. Room remains at 14/15 development poses with all 41 final views sealed. The installed renderer matched 12,288 frames across three schedules. Physical row simulations passed up to 57,344 rows on one Room camera using repeated 4,096-row fields. Learned training density remains unchanged. [Campaign decisions and evidence](https://github.com/KingdomDesignsConsulting/splat-apple/blob/1a504f47b731e3892d968532095c164fcfcc8e2b/Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration/phase291_320/PHASE450_CAMPAIGN_CHECKPOINT.md).

## Phases 476–490 · Local macOS application

The private arm64 viewer verified two M4 checkpoints and eight recorded training views. Fresh Room and Kitchen renders remain unqualified. GPU contention blocked Room admission. No new renderer frame was produced. [Native qualification](https://github.com/KingdomDesignsConsulting/splat-apple/blob/278a89928773c702cf96b8baecbad78cd3d6cdb0/Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration/phase291_320/PHASE485_490_RESULTS.md) · [Viewer guide](https://github.com/KingdomDesignsConsulting/splat-apple/blob/278a89928773c702cf96b8baecbad78cd3d6cdb0/Native/SplatApple/README.md)
