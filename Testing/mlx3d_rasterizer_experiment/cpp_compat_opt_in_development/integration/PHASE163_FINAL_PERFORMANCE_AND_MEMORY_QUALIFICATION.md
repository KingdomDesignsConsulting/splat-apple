# Phase 163 final performance and memory qualification

**Integrated correctness PASS.** Retain the exact Phase 155 opt-in runtime. Frozen Phase 155 source digest `313ce51b43a0eb41bc50e4931d8ba1b7ce517f1372f3fea9b526c26e9f8bd7dd`. Rank8 native digest `a49953c1a18e84096ca08e5b386024cf17c8f524f740a0ba9e906516cc47b978`. The candidate was measured against the frozen qualified release `006330276a6e6737cea22f7bdd2ce5e21c2286e8` and the unchanged Phase 155 integrated baseline `c9e7c1a`.

| Segment | Release ms | Phase 155 ms | Rank8 ms | Rank8 vs release, paired Δ ms | Rank8 vs Phase 155, paired Δ ms |
|---|---:|---:|---:|---:|---:|
| continuous_small | 2.746 | 2.073 | 2.176 | -0.561 (-0.843 to -0.032) | +0.033 (-0.110 to +0.143) |
| fullhd_sparse | 117.232 | 114.277 | 114.425 | -3.349 (-11.262 to +1.435) | -0.386 (-120.513 to +22.398) |
| fullhd_moderate | 311.740 | 282.228 | 278.827 | -23.949 (-229.343 to +3.813) | -1.251 (-52.606 to +4.641) |
| fullhd_dense | 577.060 | 465.905 | 409.952 | -90.211 (-284.926 to -53.882) | -36.402 (-101.795 to +1.517) |
| highres_sparse | 178.081 | 177.088 | 176.790 | -2.559 (-9.971 to +0.815) | -0.899 (-87.488 to +12.117) |
| highres_moderate | 636.912 | 557.733 | 479.084 | -163.953 (-452.595 to -1.891) | -75.094 (-145.266 to +4.489) |
| highres_dense | 900.615 | 966.315 | 963.201 | +77.470 (-45.398 to +168.803) | +41.837 (-178.816 to +147.345) |
| small_transition | 148.888 | 4.633 | 3.582 | -87.633 (-146.135 to -62.525) | -1.364 (-2.948 to +0.111) |

Fresh campaign: 51 verified workers, 0 resumed checkpoints, 880 RGB pairs, highest admitted GPU 29%, lowest admitted free RAM 53%. The rank8 candidate passed 65 fresh API contracts and 10 dispatch boundary cases. The source-identical Phase 155 audit rechecked its 65 contracts, five boundaries, legacy routes, loader and installation evidence. The machine-readable audit verifies source identity, raw reports/logs, checkpoint hashes, seeds, dependencies, and GPU admissions.

Broad fallback, hardware, shared concurrency, training, and production default promotion remain outside the qualified result. PR #1 remains draft. [Evidence and hash index](qualification_evidence/phase156_163/).

## Recommended runtime versus frozen release

| Segment | Phase 155 paired median Δ ms | Block range ms |
|---|---:|---:|
| continuous_small | -0.601 | -0.833 to -0.054 |
| fullhd_sparse | -7.015 | -20.944 to +104.246 |
| fullhd_moderate | -23.569 | -226.506 to +50.309 |
| fullhd_dense | -47.674 | -283.673 to +17.240 |
| highres_sparse | -0.702 | -11.061 to +70.132 |
| highres_moderate | -157.019 | -315.593 to +160.536 |
| highres_dense | +80.500 | +15.466 to +119.025 |
| small_transition | -71.517 | -143.250 to -61.673 |

Rank8 remains a separate reviewable experiment. The dense high-resolution fallback kept radix4 and was materially slower than Phase 155 in two blocks. The timing cause is unresolved. [Recommended experimental branch](https://github.com/KingdomDesignsConsulting/splat-apple/tree/experiment/m4-phase163-release-candidate).
