# Phase 326 Room train-only submap recovery

The first CPU reconstruction produced a 251-view primary and a 24-view secondary. The secondary includes all four missing training views and shares 20 cameras and 5,963 triangulated feature observations with the primary. The verified initial SQLite file only changed its two transaction counters when opened by mapping. Widening the match overlap subsequently yielded no new pair rows and stopped before mapping. The original attempts and coverage gate stay part of the record.

Authenticate both original submaps and the original training database by exact source digests. Align the secondary to the primary with PyCOLMAP's reprojection-based similarity solver under seed 17 and 4 px maximum error. Require a finite positive scale and a proper rotation. Independently require at least 15 of the 20 shared cameras to meet all of the following:

- At least 30 feature observations triangulated in both training submaps.
- Camera-center displacement at most 5% of the primary training-camera radius and rotation difference at most 5°.
- At least 50% of shared observations reprojecting within 4 px in both directions with positive depth.

Seed a new reconstruction with the 251 original training poses and the four aligned secondary poses. The secondary landmarks are used only for alignment. Discard all seed landmarks before triangulating from the original, independently authenticated training matches. Use the primary shared PINHOLE calibration. Run CPU triangulation followed by at most 35 global bundle-adjustment iterations with trained focal-length refinement and fixed principal point. Use three CPU threads and the previous 1,800-second numerical job limits. The frozen feature DB stays byte-identical, while a disposable DB is used for triangulation. A changed disposable DB must pass the same exact counter-only proof.

Retain the unchanged requirements of exactly 255 registered training images, a single finite PINHOLE camera, at least 4,096 points, authenticated feature-index backlinks and observations from two distinct training cameras per track. Require mean reprojection error no more than 0.25 px above the first primary map and p95 stored point error no more than 0.75 px above it. Each added view must have at least 30 tracked 3D observations and at least 30 observations linked to a primary view. All its tracked points must have positive depth and p95 independent reprojection error at most 4 px. These added-view gates prevent a pose record alone from qualifying a view. Retain any rejected result. The process uses no supplied all-view calibration or pose and no development or final images.

Use the pinned CPU environment, original immutable private attempt, and exclusive new output directory.

```sh
d=Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration/phase291_320
python "$d/merge_phase326_room_submaps.py" \
  --original-run "$ROOM_ORIGINAL_ATTEMPT" --manifest "$d/phase325_room_metadata_split.json" \
  --wheel "$PYCOLMAP_WHEEL" --out "$ROOM_MERGED_ATTEMPT"
```
