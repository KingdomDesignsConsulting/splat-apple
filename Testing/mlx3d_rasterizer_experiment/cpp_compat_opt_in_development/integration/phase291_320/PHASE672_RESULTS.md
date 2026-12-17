# Phase 672 · Living Room landmark support for camera matching

Three original-reference screening arms did not recover a new qualified known pose or a new complementary training case. Applying the descriptor ambiguity check at the 3D point level preserved the nine direct controls and came closest to a new pose at 49 inliers. Combining that bank with the original same-grid matches preserved the same nine, with 42 inliers in its closest additional candidate. Neither reached the ten-control gate.

The descriptor and optical-flow arm joined separately supported target correspondences before pose estimation, deduplicated one physical image site and one map point per correspondence, and required at least five actual inliers from each modality. Six of twelve poses passed the frozen geometry and known-pose checks. Each of the six also passed with either standalone bank, so the arm did not meet its requirement for a new complementary case. None of these three arms accessed the flythrough.

A separate localization-only atlas joined the 250 registered original training views with 738 intermediate training views. The intermediate descriptors contribute 382,032 observations of 69,129 points already in the frozen original-world map. Their XYZ values and original track IDs were preserved. Each candidate point needed two original geometric track observations after excluding the query, plus either two actual original descriptor votes or one original descriptor vote corroborated by an intermediate view at least 20 native frames from the original voting reference. Matching and the unchanged pose checks ran at the calibrated native pixel scale.

The bridge-supported arm preserved all nine previously accepted direct controls and qualified one additional known pose. It accepted 51 inliers out of 98 correspondences with 3.298 pixels at the 95th percentile, nine occupied cells and four fitted inliers that required mixed original and bridge evidence. Forty-nine of 51 inliers agreed with the exact registered training track. The ten-of-twelve gate passed with all accepted poses sane. This was the sole qualified arm for the fixed flythrough retest.

The frozen bridge arm used the existing evaluation descriptor bank and checked all twenty missing targets in a CPU-only run. All twenty remained rejected. Thirteen targets reached fewer than fifty candidate pairs in every hypothesis. The remaining seven had enough candidates but lacked fifty geometric inliers. The strongest hypothesis reached thirty-three inliers, and the next highest reached twenty-three. All four prior pose rows and their paired render scores were preserved. No further scoring was run. The preview, calibration, fit, and world map were preserved, and no evaluation data entered training. The GPU remained available to Triangle Splatting.

| Evidence | SHA-256 |
| --- | --- |
| Point-level descriptor controls | `a3cd41ba5bcb04ea9149f30bd4c40158092dbaafb0d5538b26fe62ef6ce24460` |
| Same-grid union controls | `f096d211e72993cae155d100f59b6352d5d882fb83682cbba5312ce379bebafb` |
| Mixed descriptor and transport controls | `eaa26eeadee55fa192672d14f78f32b1af98ffa8ae629e804700349e1be8fe9c` |
| Bridge-supported training controls | `a9204f93fedae5cf978e19bc4b7cbdf93017f6e0ad909c5fd2a575400727a616` |
| Fixed bridge-supported flythrough retest | `cca5bcb9bcaaba1a146b9375a2472cd720f9a465978ed59543548d494bda7c3b` |
| Preserved Phase 670 paired scores | `7ddea2b5c4c5cb080329f11bfeaa1c128cf91964069bddcaa8b9c7715611cf05` |

## Phase outcome

- **672 · COMPLETE · NO ADDITIONAL FLYTHROUGH POSES.** Bridge-supported matching improved the fixed known-pose gate from 9/12 to 10/12. The frozen held-out retest recovered none of the 20 unscored targets, so the four Phase 670 poses and scores were preserved. Thirteen targets lacked 50 candidate pairs, and the remaining seven fell short of 50 valid inliers.
