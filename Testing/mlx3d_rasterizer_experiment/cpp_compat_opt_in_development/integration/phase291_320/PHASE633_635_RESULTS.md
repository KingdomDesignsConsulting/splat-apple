# Phases 633–635 · Matched native qualification

Compare the signed installed-generation SIMD renderer (A) and exact Phase 612 viewport-aware package (B) with identical inputs. The generated source differs only in Engine.swift, which includes multiple planner differences across packages. Avoid assigning any timing difference to a single implementation change. This app uses the same selected Room and Kitchen assets.

The 20 CPU preflights bind packages, scope, signed identity, all library data and each exact job. At 720p both packages produce identical output in all 12 paired captures with 360 paired visible, work-area and attenuation records matching. Recorded 720p offscreen timings overlap bounded CPU analysis in part. Treat them as verification of captured content, not a speed ranking.

| Scene | Package | 1080p presented FPS | Slowest window | Presented slots |
| --- | --- | ---: | ---: | ---: |
| Room | A | 35.398 | 34.490 | 593/600 |
| Room | B | 35.891 | 35.654 | 599/600 |
| Kitchen | B | 35.932 | 35.674 | 599/600 |
| Kitchen | A | 36.007 | 35.919 | 600/600 |

Thirty-six scheduled submissions per second, actual displayed timestamps, four 150-slot windows per trial and verified matching camera transforms and sampled moving content. The drawable measured 1920 × 1080 and the window can scale. Native scripted paths exercise rendering and presentation without measuring physical input latency. Ambiguous monitor timing and concurrent bounded CPU diagnostics limit comparative performance interpretation. Peak measured in-frame allocation 70,598,656 B and RSS 183,353,344 B. Verified lease release between all runs.

CPU manifest `9a241433407ef49155f37baa9c369911488685ffc139f7c5968a213c50979987`, 720p combined log `c1eb935a98bc00833e2c4eca4d530f12919a3a342ed46c1672cdcf542669ddfb`, first displayed pass `936a71d43570095bd80ac94c076942c4459c56b56bced92f407a5f78a3b3242f`. Use pinned [compare633.py](../../../../../Native/Flight/HD/compare633.py) and approved guard per independently bound preflight.

## Phase outcomes

- **633 · PASS · PREFLIGHT.** Authorize exact signed M4 jobs only through the single shared guard. All 20 CPU inventories passed.
- **634 · PASS · PIXEL PARITY.** Both scenes reproduced all six motion or anchor captures per scene byte-for-byte at 720p.
- **635 · PASS · FIRST DISPLAY PASS.** Both signed packages exceeded 30 presented FPS overall and in every 150-slot window at rendered 1920 × 1080, in the first scripted pass.
