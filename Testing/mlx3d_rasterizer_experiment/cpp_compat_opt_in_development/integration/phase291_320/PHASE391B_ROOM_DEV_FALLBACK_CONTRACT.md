# Phase 391B · Bounded matching fallback for three Room development rejections

The primary localization accepted 12 of 15 development views. Preserve those rows and the original adverse result. This follow-up uses the same immutable 251-camera map, training-only SQLite database, 15-view role split, original trained calibration, and numerical acceptance thresholds. It may stage only the three rejected source images, verifying their original content hashes. Final image pixels remain sealed.

For each rejected view use the following predetermined attempt order and accept the first method that passes every existing test:

| Order | Candidate neighbors | Matching policy |
| --- | ---: | --- |
| 1 | 48 registered views | Original descriptor matching and ranking |
| 2 | 72 registered views | Original descriptor matching and ranking |
| 3 | 72 registered views | Require votes from at least two registered views before the original ranking and uniqueness |

Temporal rank, sorting tie breaks, CPU SIFT, pinned PyCOLMAP ABI, fixed PINHOLE calibration, seeded pose refinement and every p95/inlier/coverage/depth check remain the original implementation. The imported Phase 326 module sets its BLAS/OMP environment requests to three before loading NumPy. The initial command's one-thread environment request was overridden. Keep the legacy-effective requests for both attempts and record them without inferring internal threadpool behavior.

Record each consulted neighbor list and attempted verdict privately. Stage each rejected development image exactly once for the follow-up. Require all 15 accepted poses in the composite receipt before freezing a development companion pack. Count the primary 15 plus the three restaged files as 18 source-image staging reads over 15 distinct development views. The four unregistered training images and all 41 sealed final views are excluded from both attempts. The old 255-registered-view result retains its original incomplete disposition.

## Reproduction

Use the original Phase 391 environment and paths. Provide the authenticated primary failure receipt as `--parent`.

```sh
d=Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration/phase291_320
p="$PWD/results/phase291-320"
umask 077
python "$d/localize_phase391b_room_dev.py" \
  --work "$p/phase326-room-20261209-203629" \
  --images ../../Scenes/360_v2/room/images_2 \
  --manifest "$d/phase325_room_metadata_split.json" \
  --wheel "$PYCOLMAP_WHEEL" \
  --parent "$p/phase391-room-dev-20261211-104333.json" \
  --out "$p/phase391b-room-dev-$(date -u +%Y%m%d-%H%M%S).json"
```

[Primary gate and provenance](PHASE391_ROOM_251_DEV_LOCALIZATION_CONTRACT.md)
