# Phase 496 · Repaired Room geometry and development eligibility

Authenticate the [475G first refined map](PHASE475E_G_RESULTS.md) and independent audit 9ecfdd86a7cf34e3b48d907fbf77bfc9821dc166f88c4d8d34bdd3a01ee94be3. Keep the earlier 14/15 poses and all failed attempts immutable. Verify original 325 role manifest, 326 feature database, PyCOLMAP 3.13.0 wheel and loaded extension. Use CPU only with three extractor threads and one BLAS thread.

## Independent training support before development access

Read geometry only. Use the newly reconstructed tracks, with no transfer of the earlier poses. A qualifying landmark has direct observations from both training brackets 299 and 301 and at least one third distinct training camera. Require finite projections and positive depths, at most two native pixels reprojection error for those observations and at least 1.5 degrees pair parallax. Count a landmark once. This is independent of development data. The new reconstruction and old one share training features.

Use linear center and polar rotation interpolation at 25%, 50% and 75% of the bracket. Project into a 4 × 4 native grid. At every weight and among landmarks remaining in the same in-frame cell at all three weights require ≥29 tracks outside cell 15 (historical 14 plus 15) and ≥5 tracks in each of at least three other cells. Compare counts as a new support screen, never add old tracks to the new map. Require independent review before continuing.

## All 15 development poses

Only after support passes, authorize the original fifteen Phase 325 development images for frozen localization against this 255-view training map. Verify identities against the original receipts. Read no training photographs, supplied calibration, all-view reconstruction or final targets. Keep all 41 final roles sealed. Use [Phase 391](PHASE391_ROOM_251_DEV_LOCALIZATION_CONTRACT.md) CPU extraction, nearest 24 registered views and the original seeded fixed-calibration estimator. Only for failed poses apply the pre-existing [391B](PHASE391B_ROOM_DEV_FALLBACK_CONTRACT.md) sequence (48,1), (72,1), (72,2). No per-view tuning. Stop at first pass per image. Preserve every result. Require ≥50 inliers, ≥25% inlier ratio, p95 ≤4 px, ≥4 occupied cells, ≥15% span on each axis and positive depth. Do not score a subset. Require 15/15 and independent review before any development scoring. Keep poses, names, features and images private.
