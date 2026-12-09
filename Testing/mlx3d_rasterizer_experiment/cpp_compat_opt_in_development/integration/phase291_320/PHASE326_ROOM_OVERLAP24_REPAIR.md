# Phase 326 Room map retry with overlap 24

The original selected reconstruction registered 251 of 255 training cameras. Four adjacent training views registered in the 24-camera secondary model, which shared 20 views with the largest model. The original largest model had 44,676 points, 0.6602 px mean reprojection error and 1.8696 px p95 stored point error. The header verifier reproduced the exact pre-mapping SQLite SHA-256 by decrementing only the two version counters. Coverage remains a separate failed gate.

Run one repeat with sequential pairing overlap increased from 12 to 24. Preserve quadratic overlap, no retrieval loop detection, three CPU threads, seed 17, the 35-iteration global adjustment cap and 1,800-second mapping deadline. Reuse the original database's authenticated train-only features and existing pairs from a fresh copy. Keep all original source bytes and the failure logs. Verify the old and new feature table payloads for byte equality, check every pair’s endpoints, require all original pair rows to remain exact and require new pairs. Use a separate mapping database copy so the frozen feature store can remain byte-identical during the new mapping. Accept a changed mapper database only when the exact pre-map bytes can be reconstructed by reverting the two version counters.

Start mapping from scratch with no original poses, geometry or calibration supplied. Apply the original 255-registration gate, one valid calibrated PINHOLE camera, at least 4,096 points and no single-camera tracks. Record reprojection diagnostics. The development and final images remain absent during this repair.

```sh
d=Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration/phase291_320
py=/opt/homebrew/Caskroom/miniconda/base/envs/triangle_splatting/bin/python3.11
out="results/phase291-320/phase326-room-overlap24-$(date -u +%Y%m%d-%H%M%S)"
"$py" -u "$d/repair_phase326_room_overlap24.py" --original-run "$ROOM_ORIGINAL_ATTEMPT" \
  --manifest "$d/phase325_room_metadata_split.json" --wheel "$PYCOLMAP_WHEEL" --output "$out"
```
