# Phase 671 · Living Room flythrough camera matching

Phase 671 preserved the four Phase 670 poses, the Phase 665 fitted splats, the calibrated original camera map, and the Build preview. It applied the existing inlier count, fraction, four-pixel p95, spatial coverage and positive-depth requirements to every proposed pose. Work ran on CPU, with no GPU lease or training update.

A bounded bidirectional transport candidate recreated independent short auxiliary anchors in training and tested another hop toward known target poses. Half-resolution tracking for the final hop qualified 3/12 controls, one short of the four-control gate. Both directions were represented and all accepted cases passed midpoint and target truth checks. One otherwise viable case returned 145 inliers with 4.0026 pixels p95, above the original four-pixel ceiling. A separate native-resolution final hop retained the same midpoint replay, physical tracking tolerance and geometry gate, and qualified 2/12. Neither temporal candidate ran on the flythrough.

The independent-anchor candidate tried fixed offsets of −5, +5, −10 and +10 native frames. At each offset it tried original features first, then features from contrast-limited adaptive histogram equalization. Both versions matched only against the frozen original map and required independently corroborated landmarks. Optical flow always used the original image samples. The combined candidate qualified 6/12 training controls including two new routes, one using a later native anchor with 135 inliers and one using an earlier contrast-enhanced anchor with 282 inliers. Every accepted pose had 100% inlier agreement with the known target projection within the frozen truth tolerance. Only this candidate passed qualification for a flythrough retest.

The first held-out localization attempt finished decoding and feature extraction, then stopped when the existing database reader rejected an anchor with zero detected keypoints and descriptors. It wrote no localization receipt. A separate frozen recovery source skips a query only when both feature tables contain compatible, empty records. Malformed or inconsistent rows still fail. The recovery source verified all 502 cached inputs and reused them read-only. All 96 feature rows in the two qualified training banks were nonempty, so the repaired branch could not change any training decision. The compatibility receipt preserves all twelve original trial records verbatim. Search order, matching, geometry and scoring were preserved.

The recovered evaluation checked all 20 unscored samples against the frozen map. The bounded search used 420 original decoded frames, 80 auxiliary anchor positions, and 160 feature representations. It kept all four previously accepted pose rows exactly. Seventeen targets never found a qualified anchor. Three targets found six qualified anchor variants in total, all ten native frames from their target. Four transfers retained 31–49 tracks against the 50-track minimum. Two reached the final PnP fit with 39 or 40 inliers and p95 errors of 4.346 or 4.398 pixels. The empty-feature query was skipped exactly once.

The median number of detected features for unsuccessful anchor variants was 634 with native inputs and 1,784 with contrast-enhanced inputs. This establishes that more detected features alone did not provide enough geometrically consistent original-map correspondences. The flythrough still has four qualified frames in temporal quarters one, two and four. The Phase 670 paired scores remain the appearance evidence, and no new render scores were generated.

| Evidence | SHA-256 |
| --- | --- |
| Original independent-anchor controls | `df35e7a4036b9bba343a614c2d59214f9b04a62c8045bc1b2c96e11983240db2` |
| Half-resolution transport controls | `310144b9876f1226e24216fee7fe762a5ba2c5c6045657c03de89e11bba8e987` |
| Native-resolution transport controls | `c8bbba6277339924eabde4911ceb0807e4fac235b73aa5a2469978772562d675` |
| Interrupted evaluation cache inventory | `b3e8411b8cf7fb71b6a14ae79300dd53153d1c962bea821e697520bb32868e89` |
| Recovery compatibility receipt | `7df2c42314d95d2744f9f3d5c200facb055fc5637102237ad1fde375fa6aefc8` |
| Recovered frozen flythrough localization | `d5681b8e71ae28d679a7328605b822c86a546514c5cb525b6181a7b7abf3b6e2` |
| Preserved Phase 670 paired scores | `7ddea2b5c4c5cb080329f11bfeaa1c128cf91964069bddcaa8b9c7715611cf05` |

## Phase outcome

- **671 · COMPLETE · NO ADDITIONAL FLYTHROUGH POSES.** The independent anchor method improved known-pose controls from 4/12 to 6/12 and completed the fixed flythrough retest. None of the 20 unscored samples qualified, so coverage stays at 4/24 with all Phase 670 poses and scores preserved. Seventeen targets lacked a qualified anchor and three lacked sufficient landmark support through the hop.
