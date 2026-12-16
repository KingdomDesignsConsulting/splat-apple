# Phase 653 · Spot-specific render allocation

Run a CPU-only 1080p footprint allocation experiment against the exact historical viewport-aware compositor and unchanged scene rows. Before global budget scaling, apply a smooth extent reduction to broad shell rows only. The taper starts at 144 square pixels and reaches a factor of 0.90 at 576 square pixels. Rebalance the same clipping-area limit across all rows. Retain the same RGB, covariance, alpha, identity and depth order. No scene pixels drive the allocation rule.

All four historical clipped controls replayed byte-exactly. Compare two additional reserved training controls per scene. Both spot masks are frozen from Phase 652. The gate expects at least 2% mean absolute RGB improvement and no edge-error increase in each spot, plus global PSNR within 0.01 dB and SSIM within 0.0002 on all eight views.

| Region | Mean RGB error, code values | Relative reduction | Luma-gradient RMSE |
| --- | ---: | ---: | ---: |
| Room wall | 43.142 → 42.508 | 1.47% | 5.990 → 6.194 |
| Kitchen diagonal | 39.055 → 38.937 | 0.30% | 8.528 → 9.100 |

Both spots failed both local gates. Four of eight full views missed the PSNR floor. All eight SSIM scores improved. Peak predicted work was 47,999,983 and peak realized projected boxes were 45,717,238, both within 48 million. CPU time 12.50 s and peak RSS 735,723,520 B. Independent review authenticated all 16 rendered images, verified exact masks and recalculated edge and RGB error.

A separate read-only comparison applied the exact same masks to signed historic native assets. Room mean RGB error was 13.19 at 720p, 55.99 at uniform 1080p and 44.07 at viewport-aware 1080p. Kitchen measured 38.34, 38.98 and 39.04 respectively. The Room spot is much more sensitive to the rendering path. The Kitchen edge remains wrong at both resolutions. Continue with separate hypotheses for the two spots, such as preserving foreground/background boundary coverage in Room and finding independent views that actually constrain the Kitchen diagonal.

Keep the qualified scene assets and viewport-aware preview candidate unchanged. Do not carry the allocation treatment into a native build. Main receipt 0f95aec273bb5216d95ad111c10552b5650755cf510d2e4e63242e9114c2498d and signed crop readback 40d148d4c71f7fdeb35abc386d7e9336e67a7c40f00ec812bc5eeba21190ea3d. Reproduce against authenticated data using [allocation653.py](../../../../../Native/Flight/allocation653.py).

## Phase outcomes

- **653 · REVIEWED · REJECT TREATMENT.** Small local mean error gains fell short, edges worsened and four full-frame PSNR checks regressed. Keep preview and scene assets unchanged.
