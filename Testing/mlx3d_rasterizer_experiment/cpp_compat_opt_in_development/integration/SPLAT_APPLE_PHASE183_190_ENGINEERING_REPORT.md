# Splat-Apple Phases 183–190 engineering report

Keep Phase 155 (c9e7c1aaa024260b423a4203ffbaf91d90d3294d) as the recommended forward opt-in. The original release control was 006330276a6e6737cea22f7bdd2ce5e21c2286e8. The experiment branch started at fd00846150fc9f2f28075c0272f7a48aac65266f. Physical qualification used the 24 GiB Mac mini M4 with macOS 26.7.3, pinned Python 3.13, MLX and MLX-Metal 0.32.4, MLX3D 0.3.0, and NumPy 2.4.2.

| Objective | Disposition |
|---|---|
| Extended preflight lifecycle | First dense frame −1,073.3 ms versus Phase 155. At frame 100, synchronized render totals were +1,981.5 ms versus Phase 155 and -656.5 ms versus the frozen release. |
| Observed break-even | Final Phase 155 crossovers at frames 3, 14, 30 and 80. Sequence elapsed totals including instrumentation were mixed. |
| Warmed regression and allocator history | Partial attribution. Full count reduction was associated with +16.3 ms at the warmed paired median versus synchronized counts alone. Persistent allocator or driver causality remains unresolved. |
| Adaptive preflight | Correctness qualified. Bounded count reduction rejected on measured session cost. |
| Overflow and work limits | Qualified within the tested adaptive path, with before-expansion rejection and exact recovery after injected allocation failure. |
| Reconstructed scenes | Nineteen retries shared by all three modes. Three unnecessary Phase 182 preflights. 96 bitwise RGB matches. |
| GPU hierarchy | Qualified conservative near-plane prototype, with substantial behind-camera pruning and limited reconstructed-scene pruning. |
| Stable compaction | Qualified original-index order across 110 physical masks. Full gather and identical-workspace reuse measured separately. |
| Exact hierarchical culling | 168 bitwise RGB comparisons. Exact culling qualified as an experiment. Renderer integration is rejected on measured end-to-end cost. The behind-camera stress runs were slower than Phase 155 in both blocks, and the two reconstructed scenes used fallback throughout. |
| Resource-budget integration | Adaptive preflight exact budget and experimental hierarchy scene/pixel checks qualified separately. |
| Integrated exact correctness | Phase 155 and current adapter pass 65 fresh original API contracts each. |
| Dense QHD limitation | Bounded first-transition benefit. Sustained and reconstructed-scene evidence supports the existing recommendation. |
| Final candidate | Phase 155, SHA-256 313ce51b43a0eb41bc50e4931d8ba1b7ce517f1372f3fea9b526c26e9f8bd7dd. |
| Production integration | Conditional for the established forward scope. |
| Default promotion | No promotion recommended. |
| PR #1 | Draft and unmerged. |

The campaign verified 64 fresh GPU workers and 0 reused workers. It recorded 1,465 bitwise RGB comparisons, 195 contract executions, and 110 stable mask checks, in addition to retained source-identical evidence. Peak admitted GPU usage was 33% and minimum free memory at admission was 57%. All workers had two consecutive readings at or below 35%, at least two seconds apart, under the machine-wide lease. The raw archives preserve admission history, source and dependency manifests, worker commands, checksums and individual results.

## Phase reports and machine-readable evidence

- [Phase 183 report](PHASE183_PREFLIGHT_EXTENDED_LIFECYCLE.md) · [Verified audit](qualification_evidence/phase183/phase183_lifecycle_1_audit.json)
- [Phase 184 report](PHASE184_WARMED_ALLOCATION_HISTORY_DECISION.md) · [Verified audit](qualification_evidence/phase184/phase184_history_1_audit.json)
- [Phase 185 report](PHASE185_ADAPTIVE_CAPACITY_PREFLIGHT_QUALIFICATION.md) · [Verified audit](qualification_evidence/phase185/phase185_adaptive_1_audit.json)
- [Phase 186 report](PHASE186_REAL_SCENE_PREFLIGHT_VALIDATION.md) · [Verified audit](qualification_evidence/phase186/phase186_replay_1_audit.json)
- [Phase 187 report](PHASE187_GPU_RESIDENT_HIERARCHY_TRAVERSAL.md) · [Verified audit](qualification_evidence/phase187/phase187_traversal_1_audit.json)
- [Phase 188 report](PHASE188_GPU_STABLE_VISIBILITY_COMPACTION.md) · [Verified audit](qualification_evidence/phase188/phase188_compaction_1_audit.json)
- [Phase 189 report](PHASE189_EXACT_HIERARCHICAL_CULLING_QUALIFICATION.md) · [Verified audit](qualification_evidence/phase189/phase189_culling_1_audit.json)
- [Phase 190 report](PHASE190_FINAL_ARCHITECTURAL_QUALIFICATION.md) · [Verified audit](qualification_evidence/phase190/phase190_contracts_1_audit.json)

## Reproduction

The experiment branch is experiment/m4-phase183-preflight-lifecycle. Set SPLAT_CONDA_EXE when Conda is unavailable on PATH. Asset workers read the verified local layout from SPLAT_SCENE_ROOT or the existing scene manifest.

~~~sh
B=Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration
bash "$B/run_phase183_190.sh" 183 --attest-m4 --out phase183_lifecycle_NEW.json
bash "$B/run_phase183_190.sh" 184 --attest-m4 --out phase184_history_NEW.json
bash "$B/run_phase183_190.sh" 185 --attest-m4 --out phase185_adaptive_NEW.json
bash "$B/run_phase183_190.sh" 186 --attest-m4 --out phase186_replay_NEW.json
bash "$B/run_phase183_190.sh" 187 --attest-m4 --out phase187_traversal_NEW.json
bash "$B/run_phase183_190.sh" 188 --attest-m4 --out phase188_compaction_NEW.json
bash "$B/run_phase183_190.sh" 189 --attest-m4 --out phase189_culling_NEW.json
bash "$B/run_phase183_190.sh" 190 --attest-m4 --out phase190_contracts_NEW.json
~~~

The executed top-level entries invoked the corresponding Python runners under the pinned Conda environment with numbered output paths. Worker logs preserve their exact executables and arguments. For a missing worker, use a fresh output path and --resume-from with the prior artifact directory. CPU audits reproduce the aggregates without replaying verified GPU work.

GitHub holds the authoritative archive. Reconstructed scene binaries stay local. Google Drive archival remains outstanding under the existing access restriction.
