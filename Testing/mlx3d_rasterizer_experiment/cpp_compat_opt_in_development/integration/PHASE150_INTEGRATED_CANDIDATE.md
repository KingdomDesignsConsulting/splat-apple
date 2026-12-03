# Phase 150 integrated candidate

**PASS.** Nine fresh workers passed 65 contracts, five native dispatch edges and 124 paired frame hashes. The comparison is integrated vs the prior Phase 143 wrapper with the same host adapter. Four fresh process blocks each exercised a large-to-small transition and a restore over six cycles, including two deliberate fallbacks. First and warmed timing include whole frame synchronization.

| Metric | Median paired delta (ms) | Range (ms) |
|---|---:|---:|
| small_first_delta_ms | -232.020 | -267.828 to -111.168 |
| small_warm_delta_ms | -1.410 | -1.681 to +1.140 |
| fullhd_restore_delta_ms | -15.624 | -218.143 to +82.861 |
| highres_return_delta_ms | -33.495 | -104.865 to +251.073 |
| highres_warm_delta_ms | +14.798 | -15.382 to +162.390 |
| first_render_delta_ms | -27.138 | -384.342 to +1376.417 |

First-small-frame median differences were favorable in every block, but large frame and constructor variance was substantial, especially block 2. The table does not establish a general first/warm speedup or nonregression. The earlier clean isolated guard result remains −82.251 ms. Process-level MLX peak median change here was +0.000 MiB; retained allocator cache changed by +1.432 MiB. Both are mode-isolated and are not kernel allocations.
