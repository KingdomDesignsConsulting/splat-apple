# Phase 330 Kitchen development-only localization

Require the exact Phase 328 split and the independently reviewed Phase 329 map receipt digest before development image staging. The map gate requires all 255 frozen training names, at least 4,096 points, one finite trained PINHOLE camera, valid training-only tracks, and the frozen 2,784-pair graph. Check SHA-256 for the immutable training database, every binary model file, and each staged training image. Reaudit model, image, feature and pair memberships and all track backlinks before opening any development image. Confirm the receipt, database and model stay byte-identical after use.

Use the exact Phase 326 localization implementation for the numerical work, PyCOLMAP 3.13.0 from its pinned CPU wheel, and three CPU threads. Copy only the twelve manifest development files to a private development-only directory. Run CPU SIFT at the trained image dimensions. Query the 24 nearest training cameras by acquisition filename position using ratio-tested mutual SIFT descriptor matching and frozen-map landmarks. Use the frozen PINHOLE calibration with fixed intrinsics, 4 px LO-RANSAC, and seed 326. Require at least 50 inliers, an inlier fraction of at least 25%, p95 reprojection no greater than 4 native pixels, at least four occupied cells on the 4×4 grid, and at least 15% inlier span per axis. The inherited numerical engine checks positive camera depth and uses COLMAP pixel-corner coordinates. Require all twelve development poses. Neither final image files nor supplied all-view calibration, poses or landmarks enter the run.

The private receipt records each view's source SHA-256, dimensions, trained intrinsics, world-to-camera quaternion in wxyz order, translation and reprojection metrics. Negative receipts retain the passing and rejected records. No training or final evaluation follows from this stage on its own.

```sh
d=Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration/phase291_320
python "$d/localize_phase330_kitchen_dev.py" --work "$KITCHEN_MAP_RUN" --images "$KITCHEN_IMAGES_2" \
  --manifest "$d/phase328_kitchen_metadata_split.json" --wheel "$PYCOLMAP_WHEEL" \
  --map-receipt-sha256 "$REVIEWED_KITCHEN_RECEIPT_SHA256" --out "$KITCHEN_DEV_RECEIPT"
```
