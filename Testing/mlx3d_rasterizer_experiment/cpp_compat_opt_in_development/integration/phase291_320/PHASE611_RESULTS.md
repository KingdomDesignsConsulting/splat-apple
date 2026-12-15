# Phase 611 · Visual quality triage

Compare four pinned training views at 1920 × 1080 and score on centered 1024 × 576. Use identical app assets, cameras, and the same 48M bbox cap. Both earlier control renders reproduced byte for byte.

| Mean of two training views | Uniform PSNR | Viewport-aware PSNR | Radial fade PSNR |
|---|---:|---:|---:|
| Room | 21.317 | 21.898 | 20.409 |
| Kitchen | 19.125 | 19.903 | 18.215 |

A full radial fade lost PSNR and SSIM against viewport-aware bounds on all four views. The broad-splat-only compensated rim candidate improved mean PSNR by 0.040 dB and coverage from 0.9666 to 0.9701 against the viewport-aware comparator. Mean SSIM fell 0.00390. The corrected same-sign count of strong axis-aligned edge chains fell 14.4%, from 75,225 to 64,381. This count includes genuine object edges. Treat it as a diagnostic alongside full-image scores and inspection. The initial edge counter only tested sign consistency within pairs. Independent readback corrected that issue. Some rectangular artifacts remain visible.

The 51-camera-per-scene residual audit matched the archived selected CPU RGB hashes on all 102 training views. These cameras were excluded from the post-fit updates and were seen by the base. RGB RMSE above 0.10 covers 10.08% of Room and 14.63% of Kitchen pixels, accounting for 72.69% and 67.80% of squared error. Areas with weak sparse track depth support contribute a disproportionate share of the error. This association motivates targeted depth refinement, and does not identify the cause of individual errors. Existing fit updates constrain centers and principal axes. Test bounded multi-view depth and local geometry updates against equal-budget appearance controls before selecting models.

Four-view sweep b27fe23f72022218a29645b8ce21b23efcd46e700fd36a9d19b5028ee9ae6530. Narrow rim sweep 560a7b6b06ef53124300f48bc7442c022ff50d05c0623b18b4765f1d28e2030a. Residual audit 68baf6cbc94d64d871d7f129e718283345d52aa3bd055617e5b212913110d60f. Reproduce with quality611.py, rim611.py and residual611.py under Native/Flight/HD with the pinned scene and comparison receipts and fresh private output paths. No new development or final access. Render and audit used CPU only.

## Decisions

- 611 · REVIEWED · TRAINING ONLY. The first 1080p fidelity review favored viewport-aware bounds over the current uniform work clamp. The narrow, compensated rim fade reduced the corrected straight-edge proxy by 14.4% against the clipped comparator while SSIM fell 0.0039, so keep it experimental. Photo-fit residuals are concentrated in a minority of pixels and associated with weak depth support. Next confirm the viewport-aware candidate in native captures and test localized multi-view geometry refinement before choosing another build.
