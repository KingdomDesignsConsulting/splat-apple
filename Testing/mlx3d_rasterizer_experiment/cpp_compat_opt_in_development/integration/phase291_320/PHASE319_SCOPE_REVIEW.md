# Remaining reconstruction, scale and deployment boundaries

## Development evidence carried into final qualification

The selected source is the Phase 260 SH0 practical trainer, frozen objective and original population policy. Phase 295 trained three matched Bonsai checkpoints for 600 steps using 255 training cameras, one training-only map, 4,096 initial Gaussians, 256×192 RGB, and 15 development cameras. These reduced-resolution measurements characterize reconstruction within this acquisition.

| Seed | Development endpoint PSNR/SSIM | Training seconds | First observed 14 dB | First observed SSIM 0.40 |
|---:|---|---:|---|---|
| 20402 | 14.3630 / 0.36156 | 9.463 | Step 600, 9.463 s | Unmet |
| 20403 | 14.7219 / 0.37030 | 9.308 | Step 300, 4.767 s | Unmet |
| 20404 | 14.7312 / 0.37989 | 9.179 | Step 420, 6.506 s | Step 540, 8.307 s |

No Phase 295 evaluation sample attained 16 dB. All checkpoints ended with 4,096 Gaussians. Across the three workers, peak sampled interactions were 135,712, minimum observed free memory was 68%, peak reported MLX allocation was 204.42 MiB, maximum live-plus-cache was 320.10 MiB, and peak RSS was 323.67 MiB. These are sampled observations for this fixture. Timing starts after data setup and initial evaluation; threshold crossings are upper bounds at 60-step sampling resolution. Source: phase295_review/physical_audit.json.

The one-factor Phase 296 schedule experiment paired freshly trained filename-order controls with a constrained shuffle. The pre-continuation development observations yielded a 1.4708 dB median endpoint PSNR gain, 1.7388 dB median equal-time PSNR gain and 1.0315 median elapsed ratio. Seed 20404 failed the unchanged continuation contract. All Phase 296 endpoint results remain descriptive, including the other two seeds. Across three source-identical historical Phase 295 controls and fresh Phase 296 controls, endpoint PSNR changed by −0.9696, −0.6740 and +0.4609 dB. This variation limits cross-run inference. Source: phase296_trajectory_audit.json and phase296_physical_audit.json.

## Scope decisions

The Phase 290 synthetic evidence verified bounded 50,000-start training at 512×512 for 160 steps and 25,000-start training at 256×256 for 840 steps. The fresh portable CPU test covers a 50,000-row serialization round trip. None establishes comparable real-scene reconstruction quality or sustained recovery. An expansion in Gaussian count or resolution requires a separate admitted trial and meaningful quality evidence.

Historical private wheel installation, source-equivalent regression coverage, and separate forward-renderer qualification remain reusable for their tested scopes. This campaign has no evidence of a trained-model export/import through an application, color/camera equivalence after import, app loading latency or app deployment. Keep those objectives deferred. See PHASE316_FROZEN_BASELINE_REVIEW.md for the exact source and qualification boundaries.

Final-view scores and five-step restore-pair measurements require separate Phase 317/318 receipts. No final result can promote a competing schedule or support a generalization claim outside this acquisition.
