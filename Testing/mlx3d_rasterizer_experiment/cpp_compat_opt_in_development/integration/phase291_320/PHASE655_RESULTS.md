# Phase 655 · Localized Kitchen opacity pilot

Test a bounded local opacity increase against the Phase 654 near-surface evidence. Select only existing Kitchen interpolated rows with a stable depth band and sufficient actual visible contribution in at least two fit cameras. Disallow eligible rows with protected-region influence in fit. Fix the RGB, geometry, sparse rows and shell. For each selected row, apply one opacity increment of 0.0625. Select an equal-size, disjoint, seeded shuffled control in each supported grouping. Freeze the treatment and control before four separate nearby training views.

| Region | Changed eligible rows | Pooled local MAE reduction | Visible deeper and shell weight |
| --- | ---: | ---: | ---: |
| Bulldozer body | 512 | 1.96% | 6.039% → 5.875% |
| Bulldozer bucket | 512 | 3.39% | 2.665% → 2.431% |
| Left exposed wood | 487 | 4.22% | 2.439% → 2.198% |

All three target regions improved on all four scoring views. The candidate beat the shuffled arm and passed the frozen leakage and texture protections. Whole-image PSNR gains were 0.014–0.066 dB and SSIM increased on all four views. The pooled right wood, near mat and far mat errors increased by 0.019%, 0.030% and 0.039%, with no protected per-view increase above 0.242% versus the 0.5% ceiling. Near-mat sample counts are uneven. Counts remained within the work cap. No unsupported global opacity changes.

Continuous projected traces use the clipped 1080p CPU path and separate body, bucket, and wood masks. The challenge angles were excluded from Phase 655 fit, and the parent model originally used all training cameras. Independent review regenerated the exact changed binary bytes and verified consensus, masks and aggregation. Prepared training only, 27.19 s CPU wall time and 954,040,320 B RSS. Receipt 43175d0e80ba9873b8baaaa9d30d2604c1415077fa27260f77d18edb4413c43f. Fit seal 489d5579ba58b75bad2b4a358da64280a9eb54eb67f1de07ce21f620eb4cf401. Qualified native renderer and installed previews use the unchanged assets. Advance the sealed Kitchen fit to signed native comparison and free-flight visual inspection before considering a replacement scene asset. No Room model change.

Reproduce with [layer655.py](../../../../../Native/Flight/layer655.py) and [layer655.cpp](../../../../../Native/Flight/layer655.cpp) against the authenticated private assets.

## Phase outcomes

- **655 · PASS · CPU PILOT.** A localized opacity increment improves supported Kitchen surfaces and reduces rear color on four views while staying inside protected controls. Advance sealed assets to native comparison before any install.
