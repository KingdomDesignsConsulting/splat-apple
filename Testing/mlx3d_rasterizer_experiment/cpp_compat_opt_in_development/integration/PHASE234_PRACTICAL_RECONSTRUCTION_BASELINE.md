# Phase 234 practical reconstruction baseline

Both frozen backends used 4,096 points, 256×192 RGB, 15 training views and five evaluation views per scene. Both completed 600 steps with matching initialization, Adam and sequential camera order. The original full-map COLMAP prior is shared. This development split is separate from the independent Triangle Splatting Bonsai study.

| Scene | Mode | Steps | Initial held dB | Final held dB | Held SSIM | Train dB | Held loss | Elapsed s | Warm ms | Peak MiB | Final population |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| fern | native | 600 | 5.254 | 23.238 | 0.7957 | 23.489 | 0.0760 | 9.40 | 11.94 | 40.85 | 4096 |
| fern | candidate | 600 | 5.254 | 23.238 | 0.7957 | 23.489 | 0.0760 | 8.41 | 10.37 | 55.90 | 4096 |
| bonsai | candidate | 600 | 10.037 | 12.807 | 0.3651 | 17.767 | 0.2756 | 10.52 | 13.57 | 63.99 | 4096 |
| bonsai | native | 600 | 10.037 | 12.799 | 0.3644 | 17.780 | 0.2759 | 11.72 | 15.31 | 53.98 | 4096 |

The retained curves give measured quality every 60 steps. The reported time includes periodic evaluation and excludes initial asset loading. The dense MLX reference exceeds its validated Gaussian-pixel bound for these fixtures. The relevant matched baseline is the frozen native Phase 200 trainer.

[Audited evidence](qualification_evidence/phase231_260/phase234_foundation_1_audited.json)
