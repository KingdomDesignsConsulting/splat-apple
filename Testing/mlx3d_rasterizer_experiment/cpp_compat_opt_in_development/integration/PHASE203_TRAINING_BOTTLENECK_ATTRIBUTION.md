# Phase 203 bottleneck attribution

Stage probes synchronize each section. Medians use the two samples after the first diagnostic sample. Recomputation overlaps multiple columns. The synchronized probes cannot be added to obtain a full step time. All timings are ms.

| Fixture | Projection | Tile and sort | Forward | Loss and image VJP | Forward and compositor VJP | Projection and VJP |
|---|---:|---:|---:|---:|---:|---:|
| 4096x128x128 s0.025 | 6.77 | 4.54 | 1.39 | 11.02 | 2.37 | 15.26 |
| 4096x128x128 s0.14 | 5.88 | 3.73 | 2.21 | 11.61 | 6.05 | 10.82 |
| 4096x256x256 s0.035 | 5.29 | 3.43 | 1.34 | 42.91 | 4.59 | 12.85 |

The 256×256 workload spent approximately 43 ms in the loss and image VJP probe. That motivated separating the Gaussian filter in DSSIM. A rewrite of the native backward kernel had weaker evidence and would have changed the derivative implementation under test.

[Phase 202 measurements and probes](qualification_evidence/phase201_230/phase202_scaling_1_audited.json)
