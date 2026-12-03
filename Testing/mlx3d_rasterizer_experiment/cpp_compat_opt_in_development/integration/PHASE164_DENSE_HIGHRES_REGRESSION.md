# Phase 164 dense high-resolution fallback

**Unresolved mechanism, reproduced after a moderate predecessor.** Four fresh-process blocks and four matched predecessors used exact previous synthetic seeds, one mode per process, and the same camera order. Dense settings used 700,000 Gaussians at 2560×1440. The predecessor used five moderate QHD frames followed by scene replacement. All 72 RGB pairs matched and both paths used radix4 at the same observed slot count within each block.

| Context | Block | Slots | First release / Phase 155 ms | Warm release / Phase 155 ms | Warm paired Δ ms |
|---|---:|---:|---:|---:|---:|
| fresh | 0 | 68,672,749 | 786.69 / 803.86 | 877.28 / 1091.85 | +144.107 |
| fresh | 1 | 68,676,349 | 783.47 / 783.82 | 722.24 / 725.71 | +3.602 |
| fresh | 2 | 68,688,259 | 819.69 / 826.03 | 897.12 / 646.04 | -244.637 |
| fresh | 3 | 68,743,938 | 719.70 / 695.27 | 639.95 / 648.33 | +8.381 |
| predecessor | 0 | 68,672,749 | 2402.87 / 1465.00 | 753.68 / 940.03 | +201.338 |
| predecessor | 1 | 68,676,349 | 1418.33 / 3171.89 | 740.52 / 960.31 | +217.147 |
| predecessor | 2 | 68,688,259 | 1996.64 / 1313.65 | 657.90 / 651.64 | -2.431 |
| predecessor | 3 | 68,743,938 | 1824.77 / 1329.66 | 818.61 / 824.00 | +6.908 |

Fresh median delta was +5.992 ms, with wide variation. After the moderate predecessor it was +104.123 ms. The prior full lifecycle remains a separate retained observation, with +80.500 ms and all four blocks unfavorable. Camera validation and use of the same radix route do not explain the slowdown. Median instrumented sort/composite times were 384.07/296.72 ms on release and 440.43/375.70 ms on Phase 155 after the predecessor. The probes synchronize stages and do not isolate a GPU clock, allocator, or hardware mechanism. Keep the original release available for dense high-resolution use. This regression blocks broader experimental performance claims.
