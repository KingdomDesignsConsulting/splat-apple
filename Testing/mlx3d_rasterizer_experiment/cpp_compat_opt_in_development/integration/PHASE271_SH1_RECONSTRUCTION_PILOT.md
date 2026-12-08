# Phase 271 — SH1 reconstruction pilot

The same initial parameters, cameras, targets, and sampler seed were used within each SH0/SH1 pair. Initial RGB was bitwise identical. All runs used 4,096 initial points, 256×192 pixels, 300 steps, and 15 training and five development evaluation views per scene. The source COLMAP maps are shared between training and development. Population selection was free to diverge. Timing includes evaluations every 60 steps and excludes checkpoint and continuation checks.

| Scene | Degree | PSNR (dB) | SSIM | Elapsed (s) |
| --- | ---: | ---: | ---: | ---: |
| Fern | 0 | 22.0392 | 0.75564 | 3.732 |
| Fern | 1 | 22.0951 | 0.75432 | 3.808 |
| Bonsai | 0 | 12.7005 | 0.35800 | 4.442 |
| Bonsai | 1 | 12.9404 | 0.35815 | 4.510 |

SH1 populated its directional coefficients. Both SH1 checkpoints restored stored state exactly and reproduced the next RGB bitwise. The largest SH1 numerical next-state delta was 1.5975e-5. SH1 checkpoint files were approximately 1.25–1.27 MB, compared with 0.79–0.80 MB for SH0. This is a scoped pilot with one seed per scene and no production qualification. [Verified audit](qualification_evidence/phase261_290/phase271-audit.json)

## Phase 275 review

Keep the Phase 260 SH0 runtime and original dynamic policy as the reference. Advance SH1 to a two-block comparison at 600 steps. The early PSNR gains are small, Fern SSIM declined, and the sampler populations differed at the end. Integrated caching remains rejected for reconstruction behavior. Defer SH2/SH3 and progressive degree activation while SH1's practical benefit is uncertain. Continue scale qualification with SH0 so appearance and scale remain separate.
