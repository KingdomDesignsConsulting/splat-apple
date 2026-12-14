# Phases 551–555 · v0.65 evaluation baseline

The signed 0.6 binary, two camera manifests and two 350,000-splat models match the installed checksums. Both scene and navigation checks passed. The installed reference attained 29.76 and 29.80 presented FPS at 720p on the M4 with one missed Room presentation and none in Kitchen. The measured tour used a 30 Hz schedule. Preserve the [Phase 550 baseline](../../../../../Native/Flight/RESULTS.md).

Room geometry remained insufficient in both training reconstructions. 160 of 189 shared landmarks qualify. Counts outside the original cell at 25%, 50%, 75% and stable were 132, 128, 123 and 46. Breadth was 2, 4, 4 and 2. The requirement is three cells. Including all 189 shared tracks still leaves two cells at 25% and stable. New verified training landmarks are required. [Geometry audit](../../../../../Native/Flight/phase552_aggregate.json).

Kitchen's 392/393 archive represents 12 development views at 11 states in each of two seeds. Both crossed the historical threshold at step 240. The final-role evaluation already archived in 334 used twelve distinct cameras, with 120 unique renders and 144 labels. Its original timing gate failed. All observations are specific to their original model and cut. No raw, development or final image access for this review. [Kitchen audit](../../../../../Native/Flight/phase553_aggregate.json).

| View | 0.5 alignment | 0.6 alignment | 0.5 edge energy relative to target | 0.6 |
|---|---:|---:|---:|---:|
| Room first | -0.002 | 0.748 | 0.018 | 1.121 |
| Room second | 0.038 | 0.699 | 0.117 | 0.855 |
| Kitchen first | 0.117 | 0.527 | 0.118 | 0.656 |
| Kitchen second | 0.078 | 0.456 | 0.078 | 0.524 |

Centered 640 × 360 training crops. Alignment measures the normalized gradient dot product in luminance. Bandpass absolute errors use three fixed pairs of smoothing scales. Perceptual inspection remains required. Exact-match, shifted-edge and blurred-edge synthetic checks passed. The initial harness hit a legacy zero residual seam ratio and was corrected without changing the qualified diagnostics. Metrics receipt SHA-256 0bd47ad2c4a7ca562d9087d1eaf6aab78a202377b712837c7d2d46a611de370f.

The extended flight follows the [frozen generator](../../../../../Native/Flight/clip.py). Both arms use the same camera inputs, two full resolution anchors and four quarter-period frames plus 24 sequential center crops. Synthetic motion and offscreen timing do not measure sustained presentation.

## Decisions

- 551 · PASS. Verified installed 0.6 signature, library, navigation and 720p presentation receipts.
- 552 · INSUFFICIENT. Retain 255 training views and leave development closed. Both maps fail two breadth tests even before rejection.
- 553 · REVIEWED. Authenticate historical Kitchen development observations. Establish Flight quality with its own matched evaluation.
- 554 · PASS · TRAINING ONLY. Edge alignment improves on all four matched training views. Keep PSNR, SSIM, edge and bandpass metrics alongside visual review.
- 555 · FROZEN. Freeze existing path and a new wider path with translation, yaw, vertical movement, approach and zoom.
