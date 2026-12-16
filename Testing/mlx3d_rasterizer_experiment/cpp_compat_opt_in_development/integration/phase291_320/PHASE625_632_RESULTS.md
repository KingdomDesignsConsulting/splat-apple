# Phases 625–632 · Independent visual audit

Use the existing selected models. Authenticate frozen P566 preparation, P611 clipped controls, P612 signed native anchors, P615 and P617 context, and the P619 split. Twelve cameras per scene were chosen from 23 remaining members of the reserved training pool, stratified in thirds by distance from the earlier fit poses. The historical base model saw all training views. Keep development and final roles sealed.

Runtime and packed extrinsics agree. On the centered 1024 × 576 grid, maximum float32 corner deviation is 0.14031 pixel in Room and 0.000013 pixel in Kitchen. Prepared center crops preserve the Room half-row average and Kitchen integer origin. Three CPU routes were scored on each of 24 views, with four additional historical controls. Parent RGB is exact against the conventional compositor. Clipped anchor RGB is exact against the P611 CPU reference.

| Diagnostic | Room | Kitchen |
| --- | ---: | ---: |
| Median PSNR at 1024 | 23.67 dB | 22.25 dB |
| Median PSNR at 1080p, uniform | 20.05 dB | 18.12 dB |
| Median PSNR at 1080p, viewport-aware | 20.67 dB | 18.96 dB |
| Median paired 1080p allocation gain | +0.66 dB | +0.85 dB |
| Clipped 1080p area with alpha below 95% | 13.5% | 22.8% |
| Error share in that area | 47.3% | 48.5% |
| 1024 → clipped 1080p worst-tile share of error | 54.6% → 58.5% | 39.7% → 43.5% |
| Median common worst tiles out of 58 | 38.5 | 34.5 |

The clipped 1080 route improved on uniform in all 24 checks. All 24 still favored the 1024 route, and worst-region spatial overlap passed the fixed recurrence gate in both scenes. Mixed visibility was associated with disproportionately high error on all 24 views. The ordinary projected box-boundary weight proxy was underrepresented in 21 of 24. That proxy cannot establish the cause of a visible seam. Visibility attribution is continuous CPU weight before rounding and after pixel area averaging.

Aligned residual correlation against signed P612 captures was 0.99812–0.99898 and mean RGB absolute difference was 0.381–0.473 code values. This calibrates the CPU route at four sampled anchors. Native visibility, free-flight quality and held-out quality remain separate.

Wrong hash and correctly rehashed wrong camera order were both refused before rendering. CPU audit completed in 70.12 s at peak RSS 1,832,517,632 B. Plan 2a267e7244ba0472882bf1fa317d958ff444707b16c49333f6e41571d90113cc. Audit b080be236f992e6c3ce51966d9ff9a6ea940339077aa83d4f212750e3cbeb2f0. Negative logs 5dc94f5b61d9887bef432a7233f521c06c8c9621c627de6b2e5c7189af9d492c and 9f132250ce4a93a8c1a3125f5ec0722cda0ac5103716a334f4a2418f79eb621d. Reproduce with [audit625.py](../../../../../Native/Flight/audit625.py).

## Phase outcomes

- **625 · PASS · DIAGNOSTIC.** Freeze 12 reserved views per scene in three pose-distance strata, disjoint from recent scoring and the foreground pilot.
- **626 · PASS · CALIBRATION.** Verify exact extrinsics, prepared crop and float32 corner offsets below 0.25 pixel.
- **627 · PASS · REPLAY.** Replay the 1024 parent and historical 1080 clipped anchors byte-exactly. Compare three arms on the diagnostic panel.
- **628 · MEASURED.** Mixed foreground and shell regions and low alpha recur among the error-heavy regions in both scenes.
- **629 · MEASURED.** Worst tile deciles concentrate 58.46% and 43.51% of clipped 1080 error in Room and Kitchen.
- **630 · MEASURED.** Viewport-aware allocation improves 1080p on all 24 sampled views. The 1024 route still scores higher on every sampled view under the fixed budget.
- **631 · PASS · PROXY.** Signed native versus CPU residual correlation exceeds 0.998 on all four anchors.
- **632 · REVIEWED.** Prioritize visible coverage in mixed foreground and shell regions under the existing footprint and resource cap. Keep both baselines and document the CPU and training scope.
