# Phase 668 · Living Room flythrough qualification

Phase 668 keeps the Phase 667 reference pool as its first attempt. When that attempt fails, it tests the next two appearance-ranked seed neighborhoods and the all-camera consensus. Every match still requires votes from two distinct references. An alternate must pass the existing PnP gates. Passing alternates rank by inlier count, then 95th-percentile reprojection error, then fixed hypothesis order. Known query poses were used only for the independent sanity check after selection.

The fixed train-only gate passed with 9/12 accepted poses against a requirement of 8/12. All seven Phase 667 successes reproduced. The two additional poses had 60 and 54 inliers, with 95th-percentile reprojection errors of 3.51 and 3.51 pixels. All nine accepted poses passed sanity checks. Minimum exact-inlier precision was 90%, maximum orientation error was 0.099 degrees, and maximum center offset was 0.042% of the training-camera extent. Control receipt SHA-256 `45a245761a7343c42f76ab199313d6c8411fc7390d63aa70d4a81acf0b88b8df`.

The frozen matcher then tested the separate 24-frame flythrough against the same training map. One frame localized under the unchanged gates, with 258 of 846 correspondences accepted as inliers and a 95th-percentile reprojection error of 3.79 pixels. Across all hypotheses, 12 of the rejected frames had fewer than 50 candidate correspondences, nine had at least 50 candidates but fewer than 50 PnP inliers, and two cleared the inlier count in a hypothesis but failed another fixed pose-quality check. All 24 samples are from a single video and the localized pose is an estimate. Localization coverage alone cannot establish pose accuracy or full-scene image quality.

The exact Phase 665 seed and fitted splats were rendered at the same accepted pose and 640 × 360 resolution, then compared with the same video frame.

| One localized frame | PSNR | SSIM |
| --- | ---: | ---: |
| Initial seed | 11.93 dB | 0.3245 |
| Phase 665 fit | 15.05 dB | 0.4952 |

These scores apply to the one localized frame. Improving reliable correspondence coverage is the next evaluation priority. The localization and pairwise renders ran on CPU with no GPU lease or training updates. The private sources, snapshots, and preview app were preserved.

| Evidence | SHA-256 |
| --- | --- |
| Frozen Phase 668 matcher | `46381f169280712e6b43e54c24e457cf26cc9dbe828290638206a5f667282311` |
| Same-map training receipt | `45a245761a7343c42f76ab199313d6c8411fc7390d63aa70d4a81acf0b88b8df` |
| Held-out localization receipt | `633b3e378ff72f3c1ed8975e4a00a4de35b1f1e84765fecb5f86a89e591dbdb2` |
| Paired render scoring receipt | `508c6cfec0c6c4faf86425a19210cc9e418c6269745e60dd30a848e8bee9033e` |

## Phase outcome

- **668 · PASS · TRAINING GATE / LIMITED HELD-OUT.** The fixed training gate passed at 9/12 with all sanity checks. The separate 24-frame flythrough localized one frame. Its paired 640 × 360 CPU render scored 15.05 dB for the Phase 665 fit and 11.93 dB for its seed. Flythrough-wide appearance remains unqualified.
