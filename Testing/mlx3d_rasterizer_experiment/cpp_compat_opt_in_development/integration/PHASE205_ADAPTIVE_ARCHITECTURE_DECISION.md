# Phase 205 adaptive architecture decision

Keep the Phase 200 projected Metal forward and VJP. First test an equivalent float32 separable DSSIM and a tile expansion sized by actual overlaps. Combine them only after objective, image gradient, stable list order and bounded allocation checks pass. Keep the same cameras, Adam and initialization for integration. Hold population changes out of this candidate and evaluate a narrow growth rule against identical starts.

Use six scores from 0 to 5. Apply 25% end-to-end benefit, 20% quality, 20% scaling, 15% evidence, 10% prerequisite value and 10% feasibility. The scores are engineering estimates, with numerical correctness and GPU admission as hard gates.

| Direction | Throughput | Quality | Scale | Evidence | Prerequisite | Feasibility | Weighted |
|---|---:|---:|---:|---:|---:|---:|---:|
| Separable objective | 5 | 1 | 3 | 5 | 3 | 5 | 3.60 |
| Bounded tile expansion | 3 | 1 | 5 | 5 | 5 | 4 | 3.60 |
| Matched initializer and quality probes | 2 | 4 | 2 | 4 | 5 | 5 | 3.30 |
| One bounded cloning experiment | 1 | 4 | 3 | 2 | 2 | 3 | 2.45 |
| Native VJP rewrite | 2 | 0 | 2 | 2 | 1 | 2 | 1.50 |
| Higher-order SH | 1 | 4 | 1 | 1 | 1 | 2 | 1.70 |

The main risks are filter edge and gradient drift, unstable tie order, transient memory increases and small-sample quality variance. The checkpoint schema already limits recoverable scale. Treat any dynamic IDs or appearance extension as requiring its own state and correctness contract.

[Attribution](PHASE203_TRAINING_BOTTLENECK_ATTRIBUTION.md)
