# Phase 673 · Living Room bridge and tracking fusion

Phase 673 combined the qualified bridge-supported descriptor bank with independent auxiliary anchor matching and short optical-flow tracks. A bridge-assisted auxiliary pose had to pass the original pose geometry with at least one fitted inlier that depended on mixed original and bridge descriptor evidence. The exact auxiliary source frame was removed from both training banks, and the registered target image was excluded from original descriptor voting and track support. Held-out capture indices never entered the reference atlas.

Target correspondences were joined before PnP using one physical image site and one frozen world-point ID per correspondence. The fit kept the existing native-grid inlier, fraction, four-pixel p95, spatial and positive-depth gates. A pass needed at least five actual fitted inliers from each modality. The training gate required at least four known-pose successes with every accepted pose sane, plus one newly qualified target that neither standalone bank could qualify and whose fit contained at least one genuinely bridge-dependent target inlier.

Seven of twelve controls passed, compared with six in the previous fusion experiment. The newly accepted training pose needed a bridge-qualified auxiliary anchor to start tracking. The final fit used seventy inliers, including sixty-four target-descriptor inliers and six tracked inliers. Six target-descriptor inliers depended on mixed bridge evidence. The p95 reprojection error was 3.785 pixels, and all retained inliers agreed with the independently known projection within the truth threshold. Its standalone bridge-aware target descriptor hypothesis also passed the original pose geometry. The experiment therefore recovered zero genuinely complementary cases under the frozen definition.

Four of the five rejected training controls had no qualified auxiliary anchor. The fifth acquired one and reached eighty-one combined candidates and forty-one geometric inliers. Both counts reinforce the observed gap in reliable landmark support. There was no held-out trial, no additional score, no map or fitted-model change, and no GPU lease. The four Phase 670 poses and paired scores remain the current evidence for the flythrough.

| Evidence | SHA-256 |
| --- | --- |
| Frozen bridge-aware fusion source | `cc2d0327f7c20bc35289d166cd780ee4819d6f41085acdf80794d81554a8d59a` |
| Prior six-pose fusion controls | `eaa26eeadee55fa192672d14f78f32b1af98ffa8ae629e804700349e1be8fe9c` |
| Previously qualified bridge controls | `a9204f93fedae5cf978e19bc4b7cbdf93017f6e0ad909c5fd2a575400727a616` |
| New bridge-assisted fusion controls | `d16e7923c343b86d33469343bf9c695512aed4c1f60f1586bdffec2845a6380f` |
| Preserved Phase 670 paired scores | `7ddea2b5c4c5cb080329f11bfeaa1c128cf91964069bddcaa8b9c7715611cf05` |

## Phase outcome

- **673 · COMPLETE · FUSION QUALIFICATION HELD.** Bridge-assisted auxiliary matching improved the fusion control count from 6/12 to 7/12. The additional pose also passed with bridge-aware descriptors alone, so the predeclared complementary-recovery gate did not open. The separate flythrough was left sealed for this arm and the four existing paired scores were preserved.
