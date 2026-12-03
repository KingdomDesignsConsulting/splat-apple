# Phase 188 GPU stable visibility compaction

All 110 mask fixtures preserved exact original order. Tested empty, fully rejected, fully visible, sparse, mixed, and almost-full masks across threadgroup boundaries and non-multiple sizes up to 700,000 entries.

| Input size | Visibility | Median warm ms | Median survivors |
|---:|---:|---:|---:|
| 100000 | 0% | 0.503 | 0 |
| 100000 | 25% | 0.831 | 24890 |
| 100000 | 50% | 0.817 | 49868 |
| 100000 | 99% | 0.829 | 98961 |
| 100000 | 100% | 0.497 | 100000 |
| 500000 | 0% | 0.942 | 0 |
| 500000 | 25% | 1.385 | 124680 |
| 500000 | 50% | 1.370 | 249765 |
| 500000 | 99% | 1.455 | 494970 |
| 500000 | 100% | 0.988 | 500000 |
| 700000 | 0% | 1.151 | 0 |
| 700000 | 25% | 1.688 | 174964 |
| 700000 | 50% | 1.889 | 350182 |
| 700000 | 99% | 1.882 | 693010 |
| 700000 | 100% | 1.245 | 700000 |

The measured boundary includes converting the mask, a GPU prefix sum, a scalar readback for output size, stable index scatter where needed, and output evaluation. The renderer must recover these costs through avoided downstream work.

| Visibility at 500k | Index bytes median | Attribute bytes median | Index-only ms | Repeated gather ms | Same evaluated mask reuse ms |
|---:|---:|---:|---:|---:|---:|
| 25% | 499374 | 6991236 | 2.2317 | 1.8745 | 0.0038 |
| 75% | 1499164 | 20988296 | 1.6791 | 1.9066 | 0.0034 |

Reuse times apply when both the visibility set and source attributes are identical. The gather samples materialize the five attribute arrays in original Gaussian order.

## Decision

Stable GPU compaction qualified as an experimental component. Keep the original-index representation for the prototype. Full attribute gathers and the scalar count readback carry measurable costs. Reuse applies only when the visibility set and source attributes are identical. The renderer experiment measures whether geometry savings amortize those costs.

The evidence audit verified 2 fresh GPU workers and 0 reused workers. The highest admitted GPU reading was 0% and the lowest free memory at admission was 64%. Each worker required two consecutive readings at or below 35% at least two seconds apart. The source and dependency hashes are recorded in the machine-readable audit.

[Verified audit](qualification_evidence/phase188/phase188_compaction_1_audit.json).
