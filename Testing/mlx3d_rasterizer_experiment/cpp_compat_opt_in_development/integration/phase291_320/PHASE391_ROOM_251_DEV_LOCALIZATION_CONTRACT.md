# Phase 391 · Room development localization against 251 registered views

Qualify the frozen Room development images for a new, explicitly reduced development evaluation. Phase 326 remains incomplete under its 255-registered-view requirement. This experiment reuses its immutable primary map with 251 registered cameras and 44,676 landmarks. Its database contains exactly the 255 training-role records. The four unregistered images remain excluded from localization neighbors and any subsequent training or evaluation. The original 15 development roles are the only image pixels this job may read. The 41 final roles stay sealed.

Authenticate the original split, fixed map files, source records and SQLite bytes before reading development data. Open the training database read-only with no uncheckpointed WAL. Audit camera IDs, feature table membership and both directions of all landmark tracks. Use only registered landmarks and descriptors for matching. Stage the 15 development images separately and run CPU SIFT on the pinned PyCOLMAP 3.13.0 arm64 CPython 3.11 wheel with NumPy 2.4.6, three extractor threads and one BLAS thread. Verify the exact wheel and imported native extension. The shared M4 GPU queue is unnecessary for this CPU-only phase.

Retain the Phase 326 temporal rank, mutual nearest-neighbor, 0.8 Lowe ratio, seeded pose refinement, and fixed calibration. Require at least 50 inliers, at least 25% inlier ratio, reprojection p95 at most four native pixels, four occupied cells in a 4×4 grid, at least 15% coverage in both axes, and positive inlier depths. Take the 24 nearest registered training candidates, using original metadata rank and deterministic filename ties. Keep the full result for accepted or rejected views. Pass requires all 15. Verify source map and database bytes again after the job.

A pass supports within-acquisition development evaluation at fixed calibrated poses. Store coordinates, source hashes, and development poses privately. Publish only source identities, counts, aggregate quality and disposition. On any rejection, keep the failure receipt and defer the evaluation workload until the localization gate is resolved. The next scope is a fresh development-only companion pack and paired training-to-quality comparison for the private compact-loss candidate.

## Reproduction

Run from `Phases/active` with CPython 3.11, the isolated unpacked pinned wheel on `PYTHONPATH`, and a private unused output path.

```sh
d=Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration/phase291_320
p="$PWD/results/phase291-320"
umask 077
OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 \
  python "$d/localize_phase391_room_dev.py" \
  --work "$p/phase326-room-20261209-203629" \
  --images ../../Scenes/360_v2/room/images_2 \
  --manifest "$d/phase325_room_metadata_split.json" \
  --wheel "$PYCOLMAP_WHEEL" \
  --out "$p/phase391-room-dev-$(date -u +%Y%m%d-%H%M%S).json"
```

[Original map readback](phase326_first_map_independent_readback.json) · [Phase 358 Room provenance](phase358_room_provenance_independent.json) · [Original localization thresholds](PHASE326_ROOM_DEV_LOCALIZATION_CONTRACT.md)
