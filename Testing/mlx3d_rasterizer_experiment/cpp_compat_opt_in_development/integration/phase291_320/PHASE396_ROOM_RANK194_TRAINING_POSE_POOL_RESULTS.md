# Phase 396 Room rank-194 localization result

**Rank 194 passed. Room remains blocked at 14 of 15 accepted development poses.** The second bounded pool substituted 36 training-camera sources selected by a training-only bracket proxy. The 13 prior accepted poses and rank 300's prior rejection are preserved exactly. The original 255-camera map gate remains incomplete. The source map used here retains its 251-camera identity.

| Ordered pool | Inliers / matches | Ratio | p95 reprojection | Inlier cells | Verdict |
| --- | ---: | ---: | ---: | ---: | --- |
| 48 temporal + 24 external | 37 / 156 | 23.72% | 3.8404 px | 4 | Missed count and ratio |
| 36 temporal + 36 external | 51 / 186 | 27.42% | 3.6042 px | 6 | Passed every unchanged pose gate |

For the accepted pose the image span was 48.15% × 39.23% with all inlier depths positive. Independent CPU readback recalculated the counts, ratio, reprojection values, cell coverage, span and depth from both private archives. Exactly one original development image was reopened, for 21 cumulative staging reads over 15 development roles. Training and final image reads were zero and all 41 final views stayed sealed. No GPU worker ran.

## Rank 300 next action

The frozen diagnostic found 1,500 of 1,611 in-raster landmarks in the same bottom-right cell under the independent training-camera bracket. A follow-up audit of 27,112 verified pair rows across 12 nearby registered training cameras found 985 untracked two-view candidates meeting positive depth and the existing audit's reprojection and parallax criteria. Of those, 689 project inside the independent bracket frustum across five cells of the bottom two rows. A feature may recur across pairs, so these counts establish feasibility for a training-only multiview track audit. They provide no new landmarks or evidence that rank 300 passes.

The next test builds unique multiview track candidates on immutable training inputs, then checks triangulation, distributed geometric support and original calibration. Keep a replacement map separately scoped, preserve the current map and revalidate all 15 development poses before opening the quality lane. [Frozen diagnostic and recovery contract](PHASE396_ROOM_RANK194_TRAINING_POSE_POOL_CONTRACT.md)

| Private evidence | SHA-256 |
| --- | --- |
| Composite receipt | `e92bcf738884651d1a1b4afd4206c2b92cb8319de43605f9b6722290c6200415` |
| CPU log | `2dd4867b077feaff1329aa6c68eff08899df9b8c1fdc96ef135cc1fc531889dc` |
| First method archive | `96b91473fe2386c0abffcfdec7858b8c6c8f31a54bced440c4b604c13308fbb4` |
| Second method archive | `a089b2dadbc2acee9f416875f23280658cd658063eaec5374047ec8e50b365ce` |
