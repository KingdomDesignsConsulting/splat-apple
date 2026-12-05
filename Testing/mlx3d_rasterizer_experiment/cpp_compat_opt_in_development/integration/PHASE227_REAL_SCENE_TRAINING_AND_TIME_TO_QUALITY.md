# Phase 227 real-scene training and time to quality

Each matched pair trained 2,048 fixed SH0 Gaussians from the same seed, cameras, pixels, loss and Adam rates for 600 steps. Initial RGB hashes match. The 128×96 fixtures used nine train and three held-out photographs. The dense autodiff reference has a 2-million Gaussian-pixel interaction guard. These matched real fixtures require 25,165,824 Gaussian-pixel slots, so the applicable control is the frozen Phase 200 native trainer. The dense reference was exercised at smaller safe Phase 202 shapes. The selected scenes are reduced-resolution subsets.

| Scene | Backend | Train PSNR dB | Held PSNR dB | Held SSIM | Held loss | Train loss |
| --- | --- | --- | --- | --- | --- | --- |
| fern | native | 5.409 → 23.619 | 5.440 → 22.609 | 0.0363 → 0.8301 | 0.5704 → 0.0698 | 0.5715 → 0.0624 |
| fern | candidate | 5.409 → 23.618 | 5.440 → 22.607 | 0.0363 → 0.8301 | 0.5704 → 0.0698 | 0.5715 → 0.0624 |
| bonsai | native | 11.413 → 19.434 | 11.226 → 14.156 | 0.2073 → 0.3673 | 0.3323 → 0.2553 | 0.3250 → 0.1327 |
| bonsai | candidate | 11.413 → 19.439 | 11.226 → 14.125 | 0.2073 → 0.3661 | 0.3323 → 0.2560 | 0.3250 → 0.1323 |

| Scene | Backend | First ms | Warm ms | 600 steps s | Views/s | Peak MiB | +1 dB step/time | 15 dB step/time |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| fern | native | 38.44 | 35.49 | 29.54 | 20.31 | 11.79 | 60 / 1.89 s | 120 / 4.55 s |
| fern | candidate | 57.86 | 68.77 | 64.50 | 9.30 | 15.43 | 60 / 3.00 s | 120 / 7.68 s |
| bonsai | native | 66.75 | 50.18 | 38.65 | 15.52 | 12.80 | 60 / 3.58 s | not reached |
| bonsai | candidate | 49.06 | 36.58 | 28.13 | 21.33 | 16.24 | 60 / 1.95 s | not reached |

| Scene | Backend | Matched time budget s | Last measured step | Held PSNR dB |
| --- | --- | --- | --- | --- |
| fern | native | 29.54 | 600 | 22.609 |
| fern | candidate | 29.54 | 240 | 20.863 |
| bonsai | native | 28.13 | 420 | 14.181 |
| bonsai | candidate | 28.13 | 600 | 14.125 |

Quality is computed with the frozen loss and SSIM on both paths. Quality thresholds use the first recorded sample every 60 steps and give observed upper bounds on time to threshold. Elapsed time includes periodic quality evaluation and excludes image loading and initial quality. A common-time comparison uses the smaller observed full-run budget plus the last sampled quality under it. Phase 227 retains scalar quality trajectories and RGB digests. Reconstruction images and datasets were not archived.

[Audited comparison](qualification_evidence/phase201_230/phase227_real_1_audited.json) · [Raw quality curves, losses and memory](qualification_evidence/phase201_230/phase227_real_1.json)
