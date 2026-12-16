# Phases 662 and 664 · Expanded Living Room geometry and evaluation gate

The original 286 extracted photos remain byte-identical. Preserve all 40,755 prior tested pairs and use 857 evenly interleaved 1600-pixel training-video frames for camera geometry. Their separate PINHOLE calibration scales the original lens appropriately. CPU extraction found 1,828,526 new features and the local matcher added 6,523 pairs, of which 6,031 have at least 15 verified inliers. Isolate Python SQLite rewrites from the COLMAP SQLite runtime. The first matching attempt failed database verification and is retained without reuse. The fresh three-process retry passed integrity, the exact original table and historical pair checks, and ordered identity restoration.

The largest training graph at 30 inliers grew from 193 original frames to 257. The accepted primary reconstruction has 988 registered views, including 250 originals and 738 intermediate frames. After removing intermediate observations and recomputing landmark colors from original frames, the original-only map keeps 250 of 286 registered photos, with 248 at the existing `>=30` distinct original-supported landmark criterion. This is 169 more usable originals than the first 79-camera seed. The trimmed map keeps 70,582 landmarks, 204,176 validated observations, zero single-camera tracks and zero collapsed camera centers. Measured mean reprojection 1.287 original pixels and p90 2.480. Independent review verifies all backlinks and positive depth, with p95 2.860. Spatial continuity is imperfect across missing time spans. One overlapping old camera shows an unusually large spatial deviation and should not be interpolated blindly.

Eleven of the 15 audited replacement frame times register in the full map. Nine have at least 30 landmarks backed by original observations. All those frames still grade blurred, so geometry is separated from appearance training. An expanded original-only COLMAP map was exported privately alongside the preserved initial splat. No new appearance fit or installed preview change.

Before retesting the held-out video, run the existing frozen localization algorithm against 12 train controls, excluding each query's own references. Only two passed, below the required eight. A training-only diagnosis found 10 controls had sufficient overlap in the full reference set and only three in the selected reference subset, indicating a retrieval weakness in this use. Do not interpret training control failure as held-out image quality. No flythrough files read, no held-out pose or render produced. Keep test roles sealed.

| Evidence | SHA-256 |
| --- | --- |
| Bridge feature capture | `d7e391da2628dca1f615aba8cd3e575361d45d57a7ba759a47f7d801b0490622` |
| Preserved invalid first database | `7f5850a0284fa6e10db6eb556d038247d4021956fa8edc9cedfab6ae4707c1cc` |
| Recovered match | `21716a8b0b903a916b8736cff98bbe338ba13027fb4a9443448f2d3f546c3970` |
| Expanded map | `ebdb62308996d9784cce2e0ab497749a95109497b37734fb044236082992df14` |
| Replacement crosswalk | `312e781ff503699355bab6a5dae0add28e29d25e675f2e8ed30b96f85dacd372` |
| Localization training sanity | `fcf7cb80df3537aea060434a89ab1a539693ea3e6133923294d6747b4c26a0fa` |

Use [isolated matching](living661retry.py), [expanded map reconstruction](living662retry.py) and [read-only localization](living662consensusretry.py). Training media and frame-level geometry remain private.

## Phase outcomes

- **662 · PASS · ORIGINAL-CAMERA COVERAGE.** Registrations increased to 250 originals and 248 reached the original-only landmark support threshold. Verified expanded map saved separately.
- **664 · INCOMPLETE · EVALUATION PREFLIGHT.** Only two of 12 train-control poses passed the frozen sanity gate. Leave flythrough sealed and do not generate image quality scores.
