# Splat-Apple Phases 156–163 engineering report

Retain the exact Phase 155 opt-in runtime. This campaign investigated the two reported regressions, independently qualified a narrower radix rank buffer against both frozen baselines, and verified bounded render, startup and memory behavior. Existing production defaults and the qualified release remain at their original configuration.

| Phase | Engineering decision |
|---|---|
| 156 | [Sparse fallback regression](PHASE156_SPARSE_FALLBACK_REGRESSION.md) |
| 157 | [Integration overhead decision](PHASE157_INTEGRATION_OVERHEAD_DECISION.md) |
| 158 | [Radix histogram optimization](PHASE158_RADIX_HISTOGRAM_OPTIMIZATION.md) |
| 159 | [Memory efficiency decision](PHASE159_MEMORY_EFFICIENCY_DECISION.md) |
| 160 | [Buffer and capacity management](PHASE160_BUFFER_AND_CAPACITY_MANAGEMENT.md) |
| 161 | [Startup first render decision](PHASE161_STARTUP_FIRST_RENDER_DECISION.md) |
| 162 | [Persistent rendering decision](PHASE162_PERSISTENT_RENDERING_DECISION.md) |
| 163 | [Final performance and memory qualification](PHASE163_FINAL_PERFORMANCE_AND_MEMORY_QUALIFICATION.md) |

- Sparse fallback: **Not reproduced**. Warmed paired per-block median and range -3.751 (-9.989 to +4.532) ms versus release.
- Prior selector: **Not reproduced in the fresh-process screen**. Warmed paired per-block median and range -0.337 (-2.336 to +3.407) ms.
- Rank-byte experiment: **Rejected for integration after isolated qualification**. The warmed high-resolution paired median and range were -75.094 (-145.266 to +4.489) ms vs Phase 155. Exact stable permutation and renderer outcomes are in Phase 158.
- Fresh source-verified campaign: 51 accepted GPU workers, 0 reused from campaign checkpoints, 880 RGB pairs. Maximum accepted utilization 29%. Minimum admitted free memory 53%.
- Memory, capacity and startup retain the Phase 155 policies. Release remains conditional for the tested forward-rendering Mac mini M4, with separately qualified opt-in experiments. No general release or default promotion.

Release commit `006330276a6e6737cea22f7bdd2ce5e21c2286e8`. Phase 155 baseline `c9e7c1aaa024260b423a4203ffbaf91d90d3294d`. Experimental runtime SHA-256 `313ce51b43a0eb41bc50e4931d8ba1b7ce517f1372f3fea9b526c26e9f8bd7dd`. Rank8 native SHA-256 `a49953c1a18e84096ca08e5b386024cf17c8f524f740a0ba9e906516cc47b978`. Rank8 adapter SHA-256 `2f4909ef22f7e47bd09fcbcc32a55fbf4a7b3eabf743791f5765d278743ea3c6`. Host adapter SHA-256 `2554ff81b3ae12a40a1b7cc07b6cb79769dc0c4036216cf3bf6e8e91ada6425e`. Protected Fast SHA-256 `56a2b0351f05eede765098267e2f9e114f40916136bcdd71a5fd4bbb91e31710`.

Verified execution host: Mac16,10, Apple M4, 24 GiB, macOS 26.7.3. Caller `splat_apple` uses Python 3.13.15, MLX/MLX-Metal 0.32.4 and NumPy 2.4.2. The separate disposable runtime pins MLX/MLX-Metal 0.32.4, MLX3D 0.3.0, and NumPy 2.4.2. The audit records exact dependency fingerprints for each matrix.

[Experimental worktree branch](https://github.com/KingdomDesignsConsulting/splat-apple/tree/experiment/m4-phase156-fallback-regression) · [Evidence archive](qualification_evidence/phase156_163/) · [Reproduction instructions](RENDERER_QUALIFICATION_GUIDE.md)

Google Drive archival remains unavailable under the prior approval review. GitHub carries the evidence and integrity index.
