# Phase 670 · Living Room flythrough camera matching

Phase 670 preserved the Phase 669 two-pose evaluation checkpoint, Phase 665 fit, original camera model, and Build preview. All candidates used the existing native-grid PnP requirements, without lowering their inlier count, fraction, reprojection error, spatial coverage or cheirality requirements.

Cross-resolution fusion merged correspondences that each had independent votes from at least two original training references. It retained the nine direct training controls and rescued none of the three previously rejected controls. The strongest failed hypothesis reached 44 inliers against the 50-inlier floor. The required ten accepted controls were not met.

Backward two-hop temporal re-anchoring used verified map landmarks replenished with independent midpoint feature matches. It cleared 2 of 12 known-pose tracks against a four-track requirement. Both accepted tracks passed independent midpoint and endpoint checks. The strongest additional final pose had 60 inliers and 3.70 px p95 reprojection error, with three occupied cells against the four-cell floor. Neither failed candidate ran on the flythrough.

The independent-anchor fallback qualified 4/12 known training targets and all accepted poses passed the truth audit. All four qualified using the image five native frames before the target. The final poses had 131–840 inliers with 3.209–3.682 pixels of p95 reprojection error. Each retained inlier agreed with the known target projection under the frozen truth threshold. Seven controls found no independently localized anchor. The remaining rejected control reached 48 inliers, below the 50-inlier floor.

The frozen evaluation tested the 22 samples without accepted Phase 669 poses. For each missing sample the code proposed exactly two auxiliary frames, five and ten native frames earlier, and required a direct original-map localization before transferring landmarks through a strictly short optical-flow hop. It used the Phase 669 accepted poses only to preserve the evaluation partition. Native auxiliary frames were used for localization and were outside training and scoring.

The CPU decode produced 242 images across the bounded target windows and 44 anchor queries. Both Phase 669 poses were preserved exactly. Two additional samples passed using five- and ten-frame hops respectively. Their poses had 59 and 58 inliers, 3.84 and 3.47 px p95 reprojection error, and four and nine occupied image cells. Nineteen of the remaining twenty samples lacked a qualified anchor. One had a valid anchor but failed target pose geometry. The held-out trial `passed` field is reserved for known training truth. Held-out acceptance is recorded by each attempt's `pose` flag and the final accepted list.

| Paired CPU render, 640 × 360 | Seed PSNR | Phase 665 fit PSNR |
| --- | ---: | ---: |
| Four qualified samples, pooled | 12.10 dB | 14.74 dB |
| Newly qualified early sample | 11.19 dB | 13.32 dB |
| Newly qualified mid-clip sample | 14.38 dB | 16.31 dB |

Mean SSIM across the four frames rose from 0.4192 to 0.5332. Both earlier per-frame scores reproduced exactly. These are paired scores on four samples from one reused capture. The third quarter is unrepresented and 20 samples were excluded, so complete flythrough image quality remains unqualified. The preview and fitted splats were preserved. All work ran on CPU without a GPU lease or training update. User imagery and detailed receipts stay local.

| Evidence | SHA-256 |
| --- | --- |
| Cross-scale fusion controls | `4df8b3b52d049bf0eaf8efe4fa0e0843613ab71adf310d7adc39c32ce2dfa991` |
| Two-hop temporal controls | `4b687c799e8b96f58e695f83d4a19f4bc827b385fb5570f60f1b5edcb1558ed0` |
| Independent short-anchor controls | `f1823184023ea22e4b7e4621815ba3692c0477c2a5c2159f57eb295a6bcb8805` |
| Fixed flythrough localization | `3c84bc0c171459465507bfe36593a305adbdf6c8c6dcda507d795d6f23a5d5d0` |
| Paired render scoring | `7ddea2b5c4c5cb080329f11bfeaa1c128cf91964069bddcaa8b9c7715611cf05` |

## Phase outcome

- **670 · PASS · FOUR SCORED FLYTHROUGH FRAMES.** Independent short-hop anchors recovered two new poses toward the beginning and middle of the frozen Living Room clip. Paired CPU scoring increased from 2/24 to 4/24 samples, retaining both Phase 669 poses and per-frame scores exactly. Pooled PSNR improved from 12.10 dB for the seed to 14.74 dB for the Phase 665 fit on those four frames. Twenty samples remain unscored.
