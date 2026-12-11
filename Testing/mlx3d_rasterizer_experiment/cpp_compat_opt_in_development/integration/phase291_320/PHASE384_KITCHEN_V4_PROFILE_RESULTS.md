# Phase 384 Kitchen v4 training profile

The exactness and Room routing screens passed. On the pinned M4 Kitchen fixture, loss plus its image VJP ranked first on both training states. Raster backward was close on the ordinary state. The two should be compared on Room before choosing a shared performance target.

| Training state | Complete step median / p90 (ms) | Loss + image VJP median / p90 (ms) | Raster backward median (ms) | Forward projection median (ms) |
| --- | ---: | ---: | ---: | ---: |
| Active `train-0049` | 83.724 / 86.705 | 35.999 / 36.143 | 30.851 | 1.936 |
| Ordinary `train-0000` | 86.583 / 91.033 | 36.557 / 37.943 | 35.037 | 1.758 |

Each state has 12 synchronized complete-step samples and five independently fenced diagnostic samples, with two warmups for each series. Sampled loss cotangents matched the full training step. Independent CPU readback recomputed all timing summaries and reopened four checkpoints. Their envelopes and all 19 decoded tensors matched the Phase 383 v4 references. Diagnostic stages have overlapping work and fences. Their sum has no complete-step interpretation.

The fresh worker admitted at 13% and 15% GPU utilization, 2.126 seconds apart, with 66% free memory. Minimum sampled free memory was 64% and maximum sampled MLX live plus cache was 637,689,600 bytes. The lease lasted 20.408 seconds. Independent source readback matched all 61 manifest entries to GitHub commit `25031a6cf80435006e7eb9956c8ed00737f48c39`.

The original queue was interrupted before Phase 385 dispatch to carry the 6 GiB MLX cache cap explicitly across installed publication and preview. The Kitchen worker closed its lease and published its own complete report. The continuation authenticates this retained worker, then runs the corrected installed smoke and the predeclared Room confirmation.

- Kitchen worker supervisor SHA-256 `8a023b9763d3cf3cba70a86de96035f3e685f56eba97fa7897b71dd041b84a78`

[Overnight contract](PHASE384_385_OVERNIGHT_CONTRACT.md) · [Phase 383 controls](PHASE383_PROJECTION_QUALIFICATION_RESULTS.md)
