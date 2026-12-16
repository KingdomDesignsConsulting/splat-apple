# Phase 616 · Bounded background shell color correction

The Phase 615 audit associated high residuals with more visible weight from the synthetic background shell and lower accumulated alpha. In this test only shell RGB can change. Keep geometry, opacity, covariance, non-shell rows, intrinsics and renderer fixed.

At two fit anchors per scene, select shell splats whose continuous visible weight is at least 0.15 and dominates the pixel. Require at least four pixels in each parity half. Estimate clipped per-channel residuals with a damped solve and sign agreement across eligible halves and cameras. Prefer rows seen in both anchors. Cap changes at eight 8-bit RGB levels and at most 128 rows per scene. Both fits were sealed before opening the eight scoring images. These four reserved prepared training cameras per scene were reused from Phase 614. The original model used all training cameras.

| Scene | Changed rows | Two-anchor rows | PSNR change | SSIM change | Shell-heavy MAE | Improved views |
| --- | ---: | ---: | ---: | ---: | --- | ---: |
| Room | 127 | 3 | +0.02425 dB | +0.000303 | 0.066752 → 0.064411 | 3 of 4 |
| Kitchen | 112 | 1 | +0.03879 dB | +0.000655 | 0.112446 → 0.108218 | 3 of 4 |

Masks select pixels with a parent shell weight of at least 0.50. Masked RGB MAE improved 3.51% in Room and 3.76% in Kitchen. The full-image improvement is small and one view per scene regressed slightly. Alpha coverage is identical. Most adjusted rows had evidence from one view. The checkerboard within-view split limits single-pixel sensitivity without providing independent camera observations.

CPU 13.63 s, peak RSS 902,512,640 B. Twelve deliberately invalid mutations refused. No raw, development or final images read. Receipt 87c8c738eb586ba0a6c42afe3b00a3dbc213f24d1f1a019a04628a50c5e899bd, sealed fit 22aaac6a14b5b356dc4ac3a42e35b773d389b45cec6517c24f5efe39983a7e79, guard log 461d9f70c5851c46b78f05e75e2ab914ee5a9072f56df6dbbdc48b5574e04238. Reproduce with pinned [color616.py](../../../../../Native/Flight/color616.py).

## Decision

The small shell-only fit passed both scene gates. Retain as evidence for a broader train-only fit with per-row multi-view support. Keep the installed assets.
