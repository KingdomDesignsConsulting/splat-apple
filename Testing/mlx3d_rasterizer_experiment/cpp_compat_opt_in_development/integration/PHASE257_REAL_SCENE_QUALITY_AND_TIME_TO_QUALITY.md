# Phase 257 real-scene quality and time to quality

Each scene used an identical 4,096-point start, 15 training photographs, five held-out photographs, 256×192 targets, and 600 steps. The fixed control is the frozen Phase 230 session. Phase 234 separately supplies the same-input Phase 200 comparison. Dynamic checkpoints and previews stay local.

| Scene | Mode | Steps | Initial held dB | Final held dB | Held SSIM | Train dB | Held loss | Elapsed s | Warm ms | Peak MiB | Final population |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| fern | fixed | 600 | 5.254 | 23.237 | 0.7957 | 23.489 | 0.0760 | 8.39 | 10.38 | 56.87 | 4096 |
| fern | dynamic | 600 | 5.254 | 23.597 | 0.8037 | 23.723 | 0.0735 | 8.65 | 10.65 | 60.57 | 4269 |
| bonsai | dynamic | 600 | 10.037 | 13.044 | 0.3601 | 17.451 | 0.2628 | 10.72 | 13.84 | 65.63 | 4228 |
| bonsai | fixed | 600 | 10.037 | 12.794 | 0.3643 | 17.768 | 0.2759 | 10.48 | 13.57 | 64.81 | 4096 |

Each target is the frozen control's measured held-out PSNR at step 300. The first observed threshold time is an upper bound sampled every 60 steps. Common time is the lesser completed elapsed budget in each pair.

| Scene | Mode | Target dB | First reached step | Threshold s | Common budget s | Last sampled held dB under budget | Edit events |
| --- | --- | --- | --- | --- | --- | --- | --- |
| fern | fixed | 21.571 | 300 | 3.94 | 8.39 | 23.237 | 0 |
| fern | dynamic | 21.571 | 300 | 4.02 | 8.39 | 23.731 | 5 |
| bonsai | dynamic | 12.938 | 480 | 8.36 | 10.48 | 13.546 | 5 |
| bonsai | fixed | 12.938 | 180 | 2.96 | 10.48 | 12.794 | 0 |

[Audited evidence](qualification_evidence/phase231_260/phase257_practical_1_audited.json)
