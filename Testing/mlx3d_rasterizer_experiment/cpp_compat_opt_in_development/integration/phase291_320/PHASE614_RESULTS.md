# Phase 614 · Local interpolated splat relocation

Test whether the Phase 613 depth estimator translates to rendered gains when changing only a small set of interpolated splat positions. Both candidate binaries and their move lists were sealed before scoring. Each eligible patch required at least three agreeing depth estimates and sparse-track support. The single eligible existing splat nearest each selected patch could move at most 1% along the anchor ray. Sparse points, the 20,000-row shell and all non-position attributes were preserved exactly.

Compare the parent and candidate at 1024 × 576 against P566 prepared training RGB on four reserved training views per scene. The views were reused from Phase 613 and share capture and model history. Evaluate pooled PSNR, average SSIM, masked RGB MAE, strict per-view MSE wins and a local sparse witness. Masks use parent projections. Visibility is unverified for individual splats in those masks.

| Scene | Splats moved | Pooled PSNR | Mean SSIM | Masked RGB MAE, normalized | Improved views | Depth witness mean error |
| --- | ---: | --- | --- | --- | ---: | --- |
| Room | 178 | 25.26679 → 25.26417 dB | 0.801653 → 0.801568 | 0.046003 → 0.046207 | 1 of 4 | 1.5322% → 1.5603% (108) |
| Kitchen | 188 | 21.76221 → 21.76020 dB | 0.549779 → 0.549713 | 0.060269 → 0.060462 | 0 of 4 | 1.4150% → 1.3656% (165) |

Independent review verified the exact binary edits, all 16 PNGs and masks, and recomputed MSE and Gaussian SSIM. Room failed all five fixed gates. Kitchen passed only the depth gate. The rendered changes were small and failed the promotion gates in both scenes. The estimate-to-row association and projected masks leave visibility unresolved. Test actual contributing splats in the remaining artifacts before changing visible surface coverage or appearance. This pilot supplies neither free-flight quality nor novel-view evidence.

Run the pinned [move614.py](../../../../../Native/Flight/move614.py) with single-threaded numeric libraries and a new output directory. CPU-only, 12.55 seconds, peak RSS 806,846,464 B. Receipt 5e5985a1ec1da95b5c605a9556544545d74634de1d6511ccf04c5de8ed1c7413. Move seal 76729ee888dab141a6ace095028294bdf7fb9828b5b3d6dd1b0c8ed02cf17f10. Run log 0ce38f27d57e3ac8268c9c0e091ddbf034f065c0cccb6e6663af5a09eedfb4f1. Development and final data remained sealed. Keep private v0.66 RC2 and the 720p visual reference.

## Decisions

- 614 · REVIEWED · REJECT TREATMENT. Both scenes regressed on global and masked render metrics. Retain the parent models and diagnose visible splat contributions before another geometry mutation.
