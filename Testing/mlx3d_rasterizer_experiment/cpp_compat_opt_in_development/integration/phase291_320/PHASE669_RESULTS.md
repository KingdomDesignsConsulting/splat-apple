# Phase 669 · Living Room temporal flythrough localization

Phase 669 preserved the direct appearance-matching baseline, which qualified 9 of 12 known training poses. Each candidate applied the original full-resolution PnP requirements for inlier count, fraction, reprojection error and image coverage. Temporal candidates started from independently matched map landmarks, tracked forward and backward per frame, and ran additional checks against the known training target poses. No candidate changed the map, lens, fit or Build preview.

Sparse temporal controls qualified 0/12. Their large inter-photo motion made them a poor match for tracking across native video frames. The revised CPU decoder reproduced all 24 original training endpoints byte for byte and tracked across the intervening native frames. It qualified 1/12, below the additional four-pose temporal gate. A separate higher-resolution query-only SIFT candidate retained 9/12 direct poses and recovered none of the three remaining controls. More correspondences did not always translate into more geometrically consistent inliers.

The short-range candidate used the preceding registered training photo as the anchor and limited transport to 35 native frames. It reused 277 independently verified training frames from the contiguous transport decode. The same 12 training targets and original pose thresholds yielded 4/12 qualified controls, meeting the fixed gate. Every accepted training pose passed the independent known-pose check, including 100% of retained inliers agreeing with the target projection within eight pixels.

The fixed 24-frame flythrough kept the Phase 668 anchor pose exactly. The only other sampled frame within 35 native steps was 21 frames away. Tracking used the 20 intervening frames for pose transport without changing the fit or adding them to the scoring set. The recovered pose passed with 89/181 inliers, a 49.17% inlier fraction, a 3.665-pixel 95th-percentile reprojection error and six occupied image cells. The two qualified poses are adjacent, and the remaining 22 frames do not support a render comparison.

| Paired CPU scoring at 640 × 360 | Initial seed | Phase 665 fit |
| --- | ---: | ---: |
| Pooled PSNR, two samples | 11.73 dB | 14.92 dB |
| Mean SSIM, two samples | 0.3513 | 0.5136 |
| Newly localized sample PSNR | 11.55 dB | 14.80 dB |
| Newly localized sample SSIM | 0.3781 | 0.5320 |

These are paired scores for localized samples in one video. The matcher reused the frozen flythrough for a localization retest, and the sample coverage remains too limited for a flythrough-wide appearance claim. All experiments and renders ran on CPU. No training updates or GPU leases were taken. Preserve every baseline and keep user imagery and detailed receipts local.

| Evidence | SHA-256 |
| --- | --- |
| Sparse-control receipt | `96fe6c3c114dd6da8ea937f1f7f22595a271759b17ee6e51e554193575341e5e` |
| Contiguous-control receipt | `e351e21e35f138b8ada3fc27a294ce681cf876496468b2c2c031bba4450ec6bf` |
| Query-only fallback receipt | `d2a248e97dd42f2904ae09497454729ce7588ad190e63bd1245ed1317347cec3` |
| Short-control receipt | `c899a731989a45c6a7ecafa5044dfebe101384bf4cd785fa9d9ba53ce18fddc3` |
| Fixed flythrough localization receipt | `27a7eeaa965ed36f002627ec863cc251cee4ebfc01f1a9a176da5d615b332acc` |
| Paired render scoring receipt | `96e2e4a803235c8a44e665dac41e0a979ddc5098a65946111fd05064479ad7ff` |

## Phase outcome

- **669 · PASS · TWO SCORED FLYTHROUGH FRAMES.** Short-range temporal landmark tracking preserved the original pose and recovered one additional qualified pose. Paired CPU scoring now covers 2/24 fixed Living Room flythrough frames, up from 1/24. The Phase 665 fit improved pooled PSNR from 11.73 to 14.92 dB on those two adjacent frames. Flythrough-wide quality remains unqualified.
