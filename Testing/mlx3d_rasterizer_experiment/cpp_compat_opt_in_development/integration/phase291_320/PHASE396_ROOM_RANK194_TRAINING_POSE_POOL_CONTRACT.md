# Phase 396 · Rank-194 Room source selection from a training-camera bracket

Phase 391C accepted 13 of 15 frozen Room development poses. Its stronger rank-194 descriptor consensus gave 47 inliers out of 186 matches at 25.27%, three short of the original count requirement. The same policy now gets two bounded opportunities to draw evidence from outside the previous 72 temporal sources. The 251-camera training map, 255-name training SQLite database, the 13 accepted poses and rank 300's prior rejection are fixed. Only rank 194's original development image may be opened, once, after source freeze and preflight. No source training images or any of the 41 final images may be opened.

## Training-only source selection

The fixed training cameras immediately bracketing metadata rank 194 are at ranks 193 and 195. Interpolate their camera centers linearly at the query's metadata rank. Polar-project the same weighted average of their proper world-to-camera rotation matrices onto SO(3) by SVD with determinant correction. This proxy uses registered training-camera geometry and metadata order only. It does not use either prior rejected pose, any of its inliers, or a query descriptor for source selection. The proxy supplies no pose, match pairing or 2D geometry prior to the PnP evaluator.

Measure all registered camera-center distances from the proxy. Outside candidates must be absent from the original ordered 72-neighbor pool and have center distance at most 0.1% of the median registered-camera distance. Sort by relative rotation angle to the proxy rounded to 12 decimal places in radians, then absolute temporal rank distance, then filename. The authenticated preflight found 50 candidates in radius. Abort before any development image access if either pool cannot be formed or the ordered identity differs. The two fixed pools each have 72 distinct registered cameras.

| Attempt | Original temporal ranks | Ranked external cameras | Ordered list of metadata ranks, SHA-256 |
| --- | ---: | ---: | --- |
| 1 | First 48 | First 24 | `1de1701a138567303a93fda1fa64781cce6e5839518eda5ba13691f3245c527b` |
| 2 | First 36 | First 36 | `d3d7f4892c574f843332e95c1095302d200af5b1032e2ab3dce0f7cc1291c9e5` |

Use the original CPU SIFT and Phase 391C stronger-consensus policy for both pools. Use the 0.80 Lowe ratio, global mutual check, at least four distinct source votes, a two-vote winner margin and unique query and landmark IDs. Feed all selected pairs into the unchanged Phase 326 evaluator, keeping their full count as the inlier-ratio denominator. Require positive inlier depths, at least 50 inliers, at least a 25% inlier ratio, p95 reprojection at most 4 px, at least four occupied cells and at least 15% span on both axes. Keep calibrated intrinsics and seeded LO-RANSAC fixed. Stop after the first passing attempt. Keep attempt coordinates, vote counts, masks, source rosters and pose estimates in private evidence. The exit code reports the rank-194 outcome. The composite development gate remains `FAIL` because rank 300 is untouched, even if rank 194 passes. No quality scoring follows this run.

## Rank 300 map-support diagnostic

A separate read-only diagnostic scheduled neither image reads nor matching. It projected the 44,676 frozen 3D landmarks after authenticating the original model and both private Phase 391C attempt archives. It counted finite points with positive camera depth in the calibrated native raster, and classified centers into the original four-by-four cells. Projection measures available geometry and does not establish query visibility or descriptor correspondence.

| Projection frame | In-raster map landmarks | In bottom-right cell | Occupied cells | Source support outside the old 72 views |
| --- | ---: | ---: | ---: | --- |
| Rejected global-mutual estimate | 775 | 724 (93.4%) | 6 | 638 distinct in-raster landmarks across three cells, with none in the top two grid rows |
| Rejected cell-local estimate | 753 | 701 (93.1%) | 6 | 617 distinct in-raster landmarks across three cells, with none in the top two grid rows |
| Independent rank-299/301 training-camera bracket | 1,611 | 1,500 (93.1%) | 6 | 1,290 distinct in-raster landmarks across three cells, with none in the top two grid rows |

These estimates point to sparse distributed map support. Check whether the registered training images and existing verified feature pairs contain usable parallax and enough observations outside that cell before proposing a separately frozen, training-only map repair. In a replacement map, revalidate all accepted poses under the original development gate. Preserve the original map and hold scoring until all 15 development poses are qualified.

## CPU reproduction

Use the original pinned arm64 CPython 3.11 and NumPy 2.4.6, with the authenticated PyCOLMAP 3.13.0 wheel import environment used by Phase 391C. First omit `--images` and `--out` and add `--preflight-only`. Start the source-image run only after freezing the source and contract.

```sh
d=Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration/phase291_320
p="$PWD/results/phase291-320"
umask 077
python -B "$d/localize_phase396_room_rank194.py" \
  --work "$p/phase326-room-20261209-203629" \
  --manifest "$d/phase325_room_metadata_split.json" \
  --wheel "$PYCOLMAP_WHEEL" \
  --parent "$p/phase391c-room-dev-20261211-184648.json" \
  --images ../../Scenes/360_v2/room/images_2 \
  --out "$p/phase396-room-rank194-$(date -u +%Y%m%d-%H%M%S).json"
```

[Phase 391C results](PHASE391C_ROOM_DEV_TARGETED_MATCHING_RESULTS.md) · [Original pose gates](PHASE391_ROOM_251_DEV_LOCALIZATION_CONTRACT.md)
