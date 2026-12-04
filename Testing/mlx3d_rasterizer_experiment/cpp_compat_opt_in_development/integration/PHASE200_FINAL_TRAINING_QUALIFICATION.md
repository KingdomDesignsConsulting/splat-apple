# Phase 200 final training qualification

| Fixture | Mode | Steps | First step ms | Warm step ms | it/s | Total steps ms | Held-out PSNR initial → final | Held-out SSIM initial → final | Peak MiB |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| synthetic 19201 | reference | 24 | 717.845 | 19.266 | 51.91 | 1169.68 | 36.35 → 54.98 | 0.9825 → 0.9996 | 4.51 |
| synthetic 19201 | native | 24 | 343.745 | 16.897 | 59.18 | 734.96 | 36.35 → 54.98 | 0.9825 → 0.9996 | 3.61 |
| synthetic 19202 | native | 24 | 24.354 | 17.602 | 56.81 | 436.17 | 37.06 → 53.86 | 0.9825 → 0.9996 | 3.80 |
| synthetic 19202 | reference | 24 | 26.261 | 19.650 | 50.89 | 478.53 | 37.06 → 53.86 | 0.9825 → 0.9996 | 4.57 |
| fern 20001 | reference | 16 | 460.217 | 20.120 | 49.70 | 763.54 | 5.28 → 5.40 | 0.0064 → 0.0167 | 27.64 |
| fern 20001 | native | 16 | 213.981 | 17.439 | 57.34 | 474.61 | 5.28 → 5.40 | 0.0064 → 0.0167 | 2.16 |
| bonsai 20002 | native | 16 | 22.282 | 17.286 | 57.85 | 283.66 | 6.24 → 7.09 | 0.0954 → 0.0989 | 2.19 |
| bonsai 20002 | reference | 16 | 29.219 | 20.218 | 49.46 | 335.96 | 6.24 → 7.09 | 0.0954 → 0.0989 | 29.35 |

| Fixture | Mode | Held-out loss initial → final | Data and initialization ms | Initial quality evaluation ms |
|---|---|---:|---:|---:|
| synthetic 19201 | reference | 0.007981 → 0.000641 | 541.971 | 40.657 |
| synthetic 19201 | native | 0.007981 → 0.000641 | 101.889 | 32.406 |
| synthetic 19202 | native | 0.007590 → 0.000683 | 118.976 | 36.511 |
| synthetic 19202 | reference | 0.007590 → 0.000683 | 108.756 | 39.844 |
| fern 20001 | reference | 0.592079 → 0.580247 | 4831.112 | 646.313 |
| fern 20001 | native | 0.592079 → 0.580247 | 1129.867 | 349.706 |
| bonsai 20002 | native | 0.505121 → 0.476057 | 1427.308 | 285.927 |
| bonsai 20002 | reference | 0.505121 → 0.476057 | 1433.342 | 57.464 |

bonsai 20002 1.17× on warmed complete steps and -0.000 dB held-out delta. fern 20001 1.15× on warmed complete steps and +0.000 dB held-out delta. synthetic 19201 1.14× on warmed complete steps and -0.000 dB held-out delta. synthetic 19202 1.12× on warmed complete steps and -0.000 dB held-out delta.

4 checkpoint round trips restored stored tensors exactly. The maximum next-step parameter difference was 1.81e-07. Median checkpoint save and load were 4.615 and 6.348 ms.


The synthetic runs use 16 Gaussians and 32×32 views. Real-image runs use 64 points sampled from local COLMAP source clouds, resized 48×36 images, two training views and one held-out view. They are short integration checks rather than full-scene reconstruction. Native and matched autodiff controls use identical target images, parameters, camera order, Adam rates and L1/DSSIM loss. Startup quality precedes complete step timing. Full native RGB parity belongs to the prior protected forward renderer and is a separate numerical contract.

Validated dictionary and checkpoint operations are fixed-population only. This qualifies local research use of the source prototype. Full training, long convergence, production use and public packaging remain unqualified. Phase 155 retains its existing forward-only recommendation.

[Raw trials and audit](qualification_evidence/phase191_200/audit200.json).
