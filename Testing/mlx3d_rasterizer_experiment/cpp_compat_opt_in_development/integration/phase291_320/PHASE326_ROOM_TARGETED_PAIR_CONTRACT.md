# Phase 326 bounded Room training-pair contingency

The initial primary registered 251 of 255 training views. The wider quadratic option generated the identical 1,785-pair graph and stopped, and the secondary-to-primary alignment failed the predeclared reprojection gate. Preserve all three attempts. No development or final pixels enter this contingency.

Use the pinned original train-only features, its 251-view map and the four frozen training views missing from that map. Find all absent pairs between a missing view and an existing mapped training camera within 12 places in the filename-ordered training split. This rule yields 31 absent pairs across 16 images. Copy only the 16 images' authenticated keypoint, descriptor and calibration rows into the matching population. Run the native CPU SIFT matcher on all 120 pairs of that isolated subset, using the Phase 326 matching settings and three threads. Keep only the 31 specified new edges for candidate reconstruction. The probe reads the feature database alone and opens no image pixels.

Build new-only 2D-to-3D correspondences against the primary model's 3D tracks. Discard conflicting target feature claims and duplicate target assignments of the same 3D point. Each missing view must have at least 50 unique correspondences and at least two mapped anchor views. Use the primary frozen camera and LO-RANSAC at 4 px, seed 17, followed by up to 50 refinement iterations without refining intrinsics. Require at least 30 inliers, at least 50% inlier fraction, positive depth for all inliers, p95 reprojection at most 4 px and support from at least two mapped anchors. Every one of the four views must pass.

Only a fully passing probe creates a candidate copy of the original full training database with the 31 new rows in each matched-pair table. Verify byte-identical original pairs and feature payloads. The probe launches no mapper. Stop on an insufficient result and keep the fixed 255-view requirement. A passing result authorizes independent review of the augmented database before a fresh CPU map under the existing gates.

Use the pinned CPU environment and a new private output directory.

```sh
d=Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration/phase291_320
python "$d/probe_phase326_room_targeted_pairs.py" --original-run "$ROOM_ORIGINAL_ATTEMPT" \
  --overlap-attempt "$ROOM_OVERLAP_ATTEMPT" --alignment-attempt "$ROOM_ALIGNMENT_ATTEMPT" \
  --manifest "$d/phase325_room_metadata_split.json" --wheel "$PYCOLMAP_WHEEL" --out "$ROOM_TARGETED_PROBE"
```
