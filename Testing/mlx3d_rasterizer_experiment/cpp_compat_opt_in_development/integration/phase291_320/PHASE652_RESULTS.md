# Phase 652 · Localized source-photo support

Use the exact Phase 643 wall and Kitchen diagonal crops on the immutable P571 parent. The fit uses eight calibrated training photos, 161 log-spaced depth hypotheses, true 7 × 7 projection and a sparse-track screen for possible occlusion. Four interleaved challenge photos per scene are kept out of fit until its seal. All reserved treatment scoring and all development and final views stay untouched.

| Spot | Probed sites | Textured and unique modes | Sufficient depth votes | Passed final support criteria |
| --- | ---: | ---: | ---: | ---: |
| Room wall above chair | 513 | 8 | 3 | 0 |
| Kitchen diagonal | 140 | 105 | 16 | 0 |

There were geometrically valid nominal projections for 1,959 of 2,052 Room pairs and 560 of 560 Kitchen pairs before fit acceptance. Eligibility failed before any site could reach the challenge threshold. The result shows a lack of accepted depth evidence under the frozen procedure. It does not demonstrate that the photos omitted the region or that every alternate method will fail.

The conventional CPU parent gave the Room region 97.89% mean summed alpha and 1,379 of 8,140 pixels below 95%. Its relatively low crop error differs from the near-edge 1080p artifact. The Kitchen region gave 99.25% mean summed alpha, yet shell splats were the largest contributors at all 2,313 diagonal pixels and carried about 95.9% of their visible weight. Increasing ordinary opacity would not recover the line. Test 1080p work allocation separately. Leave scene geometry unchanged.

The independent review verified both spot origins, the four local maps, camera disjointness and sealed candidates. Receipt aba5eba53b57664422daa69a2cdfe40e4e299fbf461959e2e9d2c02babb76155. Reproduce against authenticated private inputs with [spot652.py](../../../../../Native/Flight/spot652.py).

## Phase outcomes

- **652 · REVIEWED · NO GEOMETRY CANDIDATE.** Two source-photo probes found no depth proposals passing the fixed eligibility gates. Retain both assets and investigate coverage allocation separately.
