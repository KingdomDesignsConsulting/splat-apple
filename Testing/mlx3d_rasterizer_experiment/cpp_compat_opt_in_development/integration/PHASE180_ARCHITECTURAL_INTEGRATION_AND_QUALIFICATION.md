# Phase 180 architectural integration and qualification

**PASS for exact opt-in telemetry and explicit budget checks in the tested scope.** Keep Phase 155 `c9e7c1a` as the recommended renderer and the original release `0063302` as the unchanged fallback. The separate host telemetry wrapper, workload budget and deterministic replay are available for experimentation. Keep near-plane culling, approximate LOD and hierarchy as research prototypes. The dense QHD history penalty still prevents broader default promotion.

Fresh evidence includes 25 verified GPU workers, 65 API contracts, 172 protected exact paired RGB checks and 58/58 near-plane fixture matches. Maximum admitted GPU was 30%, with at least 54% free RAM. Retained source-identical evidence covers five native dispatch boundaries, 396 rank8 sort fixtures, original legacy isolation, package and loader checks, and the prior 2,483-frame session. Real and synthetic replays exercise 15, 30 and 60 FPS planning targets at the measured medians below.

| Scenario | Frames | Phase 155 first ms | Phase 155 warmed ms | Warm p95 ms | Phase 155 FPS | Near-plane paired Δ ms |
|---|---:|---:|---:|---:|---:|---:|
| bonsai | 14 | 53.173 | 33.631 | 86.927 | 29.7 | -0.830 (-4.978 to +31.300) |
| fern | 10 | 16.027 | 14.678 | 58.842 | 68.1 | -0.344 (-3.881 to +8.191) |
| offscreen | 10 | 61.747 | 58.619 | 162.588 | 17.1 | +0.563 (-33.630 to +15.472) |
| visible | 8 | 148.593 | 193.674 | 391.315 | 5.2 | +3.601 (-3.541 to +27.610) |
| dense | 8 | 260.238 | 408.326 | 662.981 | 2.4 | +10.597 (-0.472 to +29.382) |
| boundaries | 8 | 5.161 | 3.399 | 3.522 | 294.2 | +0.048 (-0.445 to +0.831) |

The retained largest operating points remain 1M Gaussians at 2560×1440 and 2M at 1920×1080 under the documented footprints. Neither culling nor LOD raises that qualification ceiling. The new wrapper is source-checkout-only. The prior local wheel and production defaults retain their original scope.

## Next campaign

1. Profile duplicate and allocator lifetimes at the warm dense QHD transition with controlled first-frame retry and same-capacity allocation. Establish a causal mechanism before enabling new automatic policies.
2. Collect larger calibrated reconstructions and use replay with explicit workload budgets. Qualify GPU-resident node rejection only where sufficient measured whole-node savings can justify it.
3. Test chunk residency and learned or error-controlled LOD after deterministic quality and memory constraints are established. Broader platform, concurrency and training qualification remain separate.
