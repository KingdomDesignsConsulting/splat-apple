# Phase 233 Fern regression replay

Each independent worker used 2,048 Gaussians, 128×96 images, the original nine training and three held-out views, identical inputs, Adam and a shared 60-step evaluation schedule. Phase 200 and Phase 230 exchanged order between the two Fern blocks. A separate Fern block uses only bounded tiles or only separable DSSIM. Bonsai supplies a scene control.

| Scene | Block | Mode | First ms | Warm ms | Elapsed s | Peak MiB | Final held dB |
| --- | --- | --- | --- | --- | --- | --- | --- |
| fern | 0 | native | 7.57 | 4.81 | 0.74 | 11.58 | 17.884 |
| fern | 0 | candidate | 5.56 | 4.31 | 0.64 | 15.22 | 17.884 |
| fern | 1 | candidate | 5.85 | 4.30 | 0.65 | 15.19 | 17.884 |
| fern | 1 | native | 4.90 | 4.83 | 0.71 | 11.54 | 17.884 |
| fern | 2 | tiles | 4.67 | 4.53 | 0.67 | 11.19 | 17.884 |
| fern | 2 | loss | 7.70 | 4.52 | 0.67 | 15.18 | 17.884 |
| bonsai | 3 | candidate | 5.51 | 6.50 | 1.05 | 15.87 | 14.559 |
| bonsai | 3 | native | 5.94 | 5.83 | 0.83 | 12.12 | 14.558 |

The earlier 2.18× elapsed Fern regression did not reproduce in either 120-step replay. The 600-step historical result remains part of the evidence. Admission verifies prelaunch conditions. No continuous per-process GPU utilization trace establishes a causal explanation for elapsed variability.

[Audited evidence](qualification_evidence/phase231_260/phase233_foundation_1_audited.json)
