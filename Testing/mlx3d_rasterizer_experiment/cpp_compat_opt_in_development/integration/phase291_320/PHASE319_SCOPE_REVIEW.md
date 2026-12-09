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

## Final measurements

Phase 317 scored the three preselected Phase 295 checkpoints once on each of the same 22 final views. Median seed-mean PSNR was **13.8592 dB**, and median seed-mean SSIM was **0.36765**. Across seeds, the lowest-scoring view by PSNR was DSCF5789.JPG (7.65–7.92 dB), and the highest was DSCF5653.JPG (17.98–18.54 dB). These are measured bounds within this acquisition. A readback checked all 66 observations, the three source-bound worker and checkpoint receipts, and each seed's 67 append-only progress records. See [final-view readback](phase317_final_readback.json).

Phase 318 loaded each original step-600 checkpoint twice and exercised identical consecutive training views. For all three restore pairs the first RGB was bitwise identical. Later RGB differed in all three pairs, as permitted after step 601 under the predeclared numerical state contract. Seeds 20402 and 20403 passed all five state comparisons through step 605. Seed 20404 first failed at step 604 on DSCF5672.JPG, with one violating quaternion component and one violating opacity component. Maximum absolute differences across the respective *entire fields* were 5.79767e-5 and 6.84261e-5. Three workers completed their measurements; the original filename-order baseline failed the all-seed five-step contract. This limits recovery claims even after rejecting the shuffled schedule. See [recovery readback](phase318_recovery_readback.json).

Reproduce both metric readbacks from the active experiment checkout using the existing private reports. These commands use only metadata and recorded metrics.

```sh
d=Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration/phase291_320
python3 "$d/audit_phase317_318_outcomes.py" results/phase291-320/phase317-final-20261209-014107.json
python3 "$d/audit_phase317_318_outcomes.py" results/phase291-320/phase318-continuation-20261209-014107.json
```
