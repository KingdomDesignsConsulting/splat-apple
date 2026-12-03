# Phase 177 exact near-plane culling

**Research prototype, excluded from integration.** The separate Metal source digest is `f27febeaa93f11cdef91d23c768962b2b6ee79bf3704df3fa6ec2caeacfca070`. The experiment matched both RGB and native counts in 58/58 frames. It preserves depth ordering and sorted duplicate capacity. It only saves geometry work on records rejected by the existing near-plane rule. The matrix did not establish a sufficient end-to-end benefit across the target and unaffected workloads for an additional production shader path.

| Scenario | Frames | Phase 155 first ms | Phase 155 warmed ms | Warm p95 ms | Phase 155 FPS | Near-plane paired Δ ms |
|---|---:|---:|---:|---:|---:|---:|
| bonsai | 14 | 53.173 | 33.631 | 86.927 | 29.7 | -0.830 (-4.978 to +31.300) |
| fern | 10 | 16.027 | 14.678 | 58.842 | 68.1 | -0.344 (-3.881 to +8.191) |
| offscreen | 10 | 61.747 | 58.619 | 162.588 | 17.1 | +0.563 (-33.630 to +15.472) |
| visible | 8 | 148.593 | 193.674 | 391.315 | 5.2 | +3.601 (-3.541 to +27.610) |
| dense | 8 | 260.238 | 408.326 | 662.981 | 2.4 | +10.597 (-0.472 to +29.382) |
| boundaries | 8 | 5.161 | 3.399 | 3.522 | 294.2 | +0.048 (-0.445 to +0.831) |

Modes alternate in the same worker, so memory is process-wide and timing can share driver or allocator history. These results do not independently qualify a new package or the full API surface with that shader.
