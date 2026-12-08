# Phase 264 dynamic training profile and baseline

Four fresh independent Metal workers used the retained frozen objective. They measured 12 complete synchronized training steps and two separately synchronized stage probes from different cameras after training. The probe checked tile IDs and offsets against the bounded planner. The 25,000-point fixture completed a short run only.

| Workload | Warm complete step, ms | Interactions | Tile planning, ms | Frozen loss and image VJP, ms | Compositor forward with VJP, ms | Projection with VJP, ms |
|---|---:|---:|---:|---:|---:|---:|
| Fern 4,096 at 256×192 | 10.056 | 7,425–7,427 | 0.732 | 6.353 | 0.665 | 2.400 |
| Bonsai 4,096 at 256×192 | 15.596 | 99,516–103,687 | 0.971 | 6.137 | 4.942 | 2.427 |
| Dense synthetic 4,096 at 128×128 | 7.950 | 55,540–55,780 | 0.877 | 2.512 | 1.501 | 2.543 |
| Synthetic 25,000 at 256×256 | 25.550 | 86,084–86,280 | 1.283 | 8.336 | 4.297 | 10.914 |

Diagnostic values are medians of two views. Separate measurements include count, scan, scalar materialization, fill, key generation, sort, offsets and gathering. VJP probes reevaluate the corresponding forward computation. These timings overlap and cannot be added to predict whole-step cost. Complete-step timings include updates and any edits. The benchmark did not isolate Adam or population statistics costs yet.

Bonsai primary and alternate views had an order of magnitude more tile interactions than Fern, and its native compositor VJP was substantially slower. Projection-side differentiation led the larger synthetic diagnostic. Tile count/fill does not justify the first native rewrite on these measurements. The cached loss probe is retained separately; it has no bearing on the Phase 262 quality disposition. The longer Phase 262 development trajectories are the convergence baseline.

Four workers passed with maximum admitted utilization 25% and minimum admitted free memory 74%. No worker was reused.

[Worker audit and stage profiles](qualification_evidence/phase261_290/phase264-audit.json)
