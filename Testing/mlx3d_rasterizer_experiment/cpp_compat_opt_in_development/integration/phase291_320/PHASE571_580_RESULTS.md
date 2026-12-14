# Phases 571–580 · Fixed-budget density and directional color

Compare 204 fit cameras and 51 reserved training cameras per scene. The original checkpoints were trained using all 255 views. All comparisons in this phase are within the training set. Seeds, optics, scope and input pins match. Synthetic tests authenticated the split moment math, known constant and angular color fits and source-over visibility. The CPU experiment uses unchanged bounded sparse rays up to 12M. The 400,000-row viewer limit and full dense fixture costs are documented in [density feasibility](../../../../../Native/FlightTrain/DENSITY_FEASIBILITY.md).

| Scene | Split pairs | PSNR gain over 0.6 | Gain vs equal continuation | Wins vs 0.6 |
|---|---:|---:|---:|---:|
| Room | 8192 | 0.0074 | 0.1351 | 26/51 |
| Kitchen | 1185 | 0.0379 | 0.1743 | 26/51 |

Neither cleared both predeclared 0.10 dB and 30/51 thresholds against the baseline. The split sizes and original scene assets remain experimental. CPU density receipts 27ae6f7510453b54eddf18807528aab7368133c3eed89afff9932925fed2f0a6 and 6c1fcb106b07f4744570c66ab8ff5c37aa61b221ccfcb33927c8f54d184d2438.

| Target | Scene | Gain vs original | Gain vs matched constant update | Wins vs constant |
|---|---|---:|---:|---:|
| 384 | Room | 0.5910 | 0.1887 | 51/51 |
| 384 | Kitchen | 0.4312 | 0.1910 | 51/51 |
| 1024 | Room | 0.5031 | 0.1306 | 51/51 |
| 1024 | Kitchen | 0.1804 | 0.1010 | 49/51 |

SSIM and luma edge residual improved in each directional arm. Adding first-order coefficients uses 16.8 MB per scene at 350,000 rows. Clamp per-channel color delta to ±0.16 and verify finite coefficients, exact geometry identity and correct view-direction convention. Radiance changes from reflections have not been isolated from other RGB errors. No final or development reads. Native reference is separately verified. Direction receipts 4fe0a831b8b07e3dcec8c887ac72160eac06f903b5a4249fac874042e01889f2 and e6be70de79540254a487bb0de5f44afaf6ae95a1ad2f1cec8700ff7663557572. Higher-resolution transfer receipts 018849792ea7dce61270e6aeeba9f2ab615a1d4743458d06f06426a213142c03 and cbefc4b922b5111ff1904022f18d665e4e674d69b31a42d5e9644b1209e8e748.

## Decisions

- 571 · PASS · PROBE. Collect sparse visibility and residual moments under fixed compute and scene bounds.
- 572 · PASS · TRIAL. Split high-residual supported rows while preserving their initial moments.
- 573 · PASS · TRIAL. Reallocate at most 8192 weak rows. Keep 350000 and preserve the shell.
- 574 · RETAIN CONTROL. Density trial did not deliver the predeclared improvement over the original model.
- 575 · DEFERRED. Larger populations exceed the current viewer row cap and require sparse training memory.
- 576 · PASS · RESEARCH. Fit first-order color coefficients on top of the verified 765 assets.
- 577 · PASS. Check known angular fits, stable support and matched constant-color comparator.
- 578 · RETAIN FIRST ORDER. Full-image gains justify first-order validation. Higher orders remain future experiments.
- 579 · PASS · DESIGN. Use 48 bytes per point for twelve float32 coefficients. Bound reads and coefficients.
- 580 · PASS · TRAINING ONLY. Retain first-order direction for native evaluation. Improvement persists at 1024 matched target width.
