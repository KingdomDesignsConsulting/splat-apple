# Phase 204 real-scene convergence baseline

Fern and Bonsai each used 2,048 points from the registered COLMAP cloud, 12 actual photographs resized to 128×96, nine training views, three held-out views and 240 fixed-order steps. Clouds use points visible in at least one training camera. Fern uses a centered pinhole approximation of its registered SIMPLE_RADIAL camera. Source asset hashes and camera IDs are retained. The adaptive initializer used exact nearest-neighbor distances scaled by 0.9 and clamped to 0.003–0.075 scene units. The frozen initializer used a constant log-scale of −2.9.

| Scene | Initial scales | Held PSNR initial → final | Held SSIM initial → final | Train PSNR final | Held loss initial → final |
|---|---|---:|---:|---:|---:|
| fern | native | 5.44 → 20.86 | 0.0363 → 0.7561 | 21.67 | 0.5704 → 0.0933 |
| fern | calibrated | 5.49 → 21.09 | 0.0399 → 0.7630 | 21.91 | 0.5664 → 0.0911 |
| bonsai | native | 11.23 → 14.85 | 0.2073 → 0.3671 | 17.82 | 0.3323 → 0.2395 |
| bonsai | calibrated | 11.51 → 14.58 | 0.2041 → 0.4262 | 18.81 | 0.3351 → 0.2428 |

Fern improved with the nearest-neighbor initializer at the 240-step endpoint. Bonsai gained training PSNR and held-out SSIM while losing held-out PSNR. The measured effect varies by scene and metric. Later architecture comparisons reuse the frozen initializer to keep input tensors identical.

[Raw trials with 60-step quality curves](qualification_evidence/phase201_230/phase204_real_1.json)
