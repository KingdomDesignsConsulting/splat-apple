# Phase 326 Room development localization

Run only after the Phase 326 training-only Room map has registered all 255 training images. Verify source and staged-image digests, all training DB image names and both pair tables, calibrated camera identity, the complete set of registered poses, and both directions of every tracked point observation. Require two distinct training images per retained map landmark. Open the frozen database read-only. Verify its digest, the map binaries and its receipt before and after the localization job.

Stage precisely the 15 registered Phase 325 development filenames into a separate temporary directory. Extract CPU SIFT features in a new development database with the same PyCOLMAP 3.13.0 binary, RootSIFT defaults and frozen PINHOLE calibration. Take the 24 nearest training filenames in the original metadata order as descriptor candidates. This uses temporal rank and does not use published camera poses or old sparse landmarks. Match only descriptors that point to a training landmark. Use mutual nearest matches and a strict 0.8 Lowe ratio with squared Euclidean distances. Prefer repeated candidate matches before lower distance and restrict to unique 2D features and landmark IDs.

Use seeded LO-RANSAC and pose refinement with fixed trained intrinsics. Require at least 50 inliers, 25% inlier ratio, p95 reprojected inlier error at most 4 native-pixel units, at least four occupied cells in a 4×4 image grid, and an inlier range at least 15% of the image extent in each axis. Every accepted inlier must be in front of the camera. Report all 15 outcomes and require all accepted before Room development training. No final image is opened. This measures scene interpolation with localized camera poses.

Return dev SHA-256s, trained calibration and W2C poses in COLMAP corner coordinates. Store quaternions in wxyz order. The later Phase 327 input assembler handles the integer-center raster adjustment. Keep pose receipts and model bytes private. Publish source, receipt hashes, counts and numerical aggregates.

Run from the active checkout with the pinned CPU PyCOLMAP wheel on Python 3.11 and the audited package on its import path.

```sh
d=Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration/phase291_320
python "$d/localize_phase326_room_dev.py" \
  --work "$ROOM_PHASE326_RUN" --images "$ROOM_IMAGES_2" \
  --manifest "$d/phase325_room_metadata_split.json" --wheel "$PYCOLMAP_WHEEL" \
  --out "$ROOM_PHASE326_RUN/development_localization.json"
```
