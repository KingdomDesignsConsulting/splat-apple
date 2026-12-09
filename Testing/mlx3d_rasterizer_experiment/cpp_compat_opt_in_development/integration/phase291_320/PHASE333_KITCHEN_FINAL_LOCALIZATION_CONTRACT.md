# Phase 333 sealed Kitchen final localization

Require the GitHub-frozen Phase 334 scoring selection from the Phase 331 nomination and Phase 332 common-budget replay before opening any final image. Require the reviewed selection SHA, the frozen Phase 331 report and checkpoint hashes, and the exact three audited shared budgets. The selection must identify three seeds, two arms, and both endpoint and matched-time snapshots for every seed and arm. Bind the original 1.05 replay elapsed-ratio limit and actual verdict. A missed limit still permits final quality measurement of authenticated replay snapshots and remains a disqualifying gate for Phase 334. Allow an authenticated prepared state at step 0 only at time zero. The selection and this contract must be frozen before the coordinator releases the final cohort. Use the exact Phase 328 role manifest and independently approved Phase 329 CPU map receipt. Phase 331's model nomination and checkpoints are inputs to the later scoring stage. Localization uses only the immutable training map and the twelve final images as image geometry inputs.

Recheck all 255 staged training hashes, the exact 2,784-pair training graph, all model binary hashes, all landmark backlinks and the trained PINHOLE intrinsics. Stage only the twelve manifest final images in a private temporary directory and record each source SHA-256. Use the same fixed Phase 330 and Phase 326 CPU SIFT, nearest-training-view selection, mutual descriptor matching and LO-RANSAC sources. Those sources retain the 24 filename-order neighbors, squared descriptor ratio 0.64, 4 native px RANSAC and seed 326. Require at least 50 inliers, 25% inlier fraction, positive depth for all inliers, p95 reprojection no greater than 4 px, at least four occupied 4×4 grid cells and inlier coverage of at least 15% along each axis. The camera remains fixed before, during and after localization.

Exactly twelve qualified poses are required to proceed to scoring. Keep the fixed map and selection digests unchanged and preserve any rejected-view receipts. No development image pixels enter this phase. Use the private receipt for scoring with exact final source hashes, trained intrinsics, and COLMAP pixel-corner W2C quaternions in wxyz order. Publish aggregate readback only. Keep per-view final poses and hashes in the private experiment output.

```sh
d=Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration/phase291_320
python "$d/localize_phase333_kitchen_final.py" --work "$KITCHEN_MAP_RUN" \
  --images "$KITCHEN_IMAGES_2" --manifest "$d/phase328_kitchen_metadata_split.json" \
  --wheel "$PYCOLMAP_WHEEL" --scoring-selection "$KITCHEN_SCORING_SELECTION" \
  --scoring-selection-sha256 "$KITCHEN_SCORING_SELECTION_SHA256" --out "$KITCHEN_FINAL_LOCALIZATION"
```
