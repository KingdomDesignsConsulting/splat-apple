# Phase 226 integrated training candidate

Selected source `2aed0f9d5977ec06f3000fa606b9ffd6970b0906` combines actual-overlap tile expansion, separable DSSIM, the Phase 200 first-order compositor and the existing fixed-population Adam protocol. The matched pair used the same inputs and exact initial RGB. Both completed all 40 steps and the held-out PSNR delta was +0.000028 dB.

| Workload | Backend | Steps | First ms | Warm ms | Elapsed s | Peak MiB |
| --- | --- | --- | --- | --- | --- | --- |
| 4096x256x256 | native | 40 | 2559.61 | 116.28 | 7.98 | 37.02 |
| 4096x256x256 | candidate | 40 | 66.35 | 70.01 | 3.79 | 57.56 |
| 50000x512x512 | candidate | 10 | 309.71 | 361.27 | 3.51 | 306.39 |

The 50,000-point cell qualifies the exact integrated candidate for this ten-step synthetic workload. The bounded planner with the original objective also completed this shape in Phase 207 at 346.49 ms warm median and 212.57 MiB peak. The two large cells ran in separate campaigns. Warm numbers are medians after the first two steps. The Phase 226 control was slower than earlier cells and therefore insufficient by itself for a portable speed claim. See the order-balanced repeats and real-scene comparisons.

[Audited integration](qualification_evidence/phase201_230/phase226_integrated_1_audited.json) · [Repeat and stage costs](PHASE225_INTEGRATED_TRAINING_REPEAT_AND_STAGE_COSTS.md)
