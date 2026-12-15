# Phase 613 · Local training depth sweep

Reuse the exact P566 calibrated input set and the four Phase 611 training anchors. Search 65 inverse-depth samples in the interval 0.8–1.2 times the sparse inverse-depth prior. Warp 7 × 7 patches in five co-visible fit cameras and require three agreeing estimates plus an independent local consistency screen. Separate the sparse point IDs used as witnesses from those used to seed the depth search. Seal all proposals before opening the two nearby reserved training images per anchor. The 51 reserved roles were excluded from new fit steps. Their points and photos were part of the shared reconstruction history.

Accept 775 of 1,110 eligible weak patches and 493 of 621 sparse controls. On accepted sparse controls the mean absolute relative depth error improved from 1.23% to 1.02% and from 1.46% to 1.09% in Room, and from 0.50% to 0.22% and from 0.50% to 0.21% in Kitchen. Two sampled Room estimates still exceed 10% relative error. Use these as controlled depth diagnostics. Sparse landmarks with disjoint IDs still share cameras and a reconstruction and do not supply independent true depth.

On all 1,938 comparable prior, sweep and negative pairs, mean absolute Rec.709 luminance error on an 8-bit scale was 15.232 for the prior, 12.083 for the sweep, 17.430 with shuffled offsets and 17.927 with mirrored offsets. On 1,431 accepted comparable pairs the numbers were 13.052, 8.786, 16.027 and 16.700. Treat acceptance-conditioned and common-pair figures separately. The pilot mask samples textured weak regions and is not a full render quality or held-out result. No scene model changes, development or final access.

Verification receipt 5eb819043f7e72515b93fd65513102da1ab2662d6a30a439ca4abfdf723eef40, sealed proposals 3f6a421f31d9ba4c1a49d8d84fdbf5339aa54d4acab8fa120b70af061a384497, negatives 301140c73e47d013362ed388815c9757be199a46d3323cb7e67c8d379e9ba52f. Use [sweep613.py](../../../../../Native/Flight/sweep613.py) against authenticated private inputs.

## Decisions

- 613 · PASS · ESTIMATOR ONLY. Advance small photometrically checked depth candidates. No scene-asset promotion from the estimator.
