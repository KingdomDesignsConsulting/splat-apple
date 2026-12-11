# Phase 391C · Targeted Room development matching

Phase 391B accepted 13 of 15 frozen Room development views. At zero-based metadata rank 194 the best fallback had 78 inliers among 663 matches. At rank 300 the fallback met the inlier-ratio requirement and localized its support to one image grid cell. Preserve those results and the 13 accepted pose records. Restage only the two rejected development views, once each, and verify their original source hashes before a single joint CPU SIFT extraction. Keep the 41 final image files sealed.

Use the same 72 nearest registered training views, in the same order as the parent, for every attempt. The original 251-camera map and 255-name training-only database stay read-only. The database's four unregistered training views cannot contribute descriptors. All correspondence selection uses descriptor and query image coordinates before pose estimation, with unique queries and landmark IDs. Every selected pair enters the unchanged Phase 326 evaluator and remains in its inlier-ratio denominator. No model-based rematching or filtering follows the pose estimate.

| Rank | Order | Matching policy |
|---|---:|---|
| 194 | 1 | Lowe ratio 0.70, global mutual check, at least two distinct neighbor votes, winning landmark at least two votes ahead of the runner-up |
| 194 | 2 | Lowe ratio 0.80, global mutual check, at least four distinct neighbor votes, same two-vote winner margin |
| 300 | 1 | Lowe ratio 0.80, global mutual check, at least two distinct neighbor votes, round-robin across fixed 4×4 query cells with a 32-pair per-cell cap |
| 300 | 2 | Lowe ratio 0.80, mutual check independently within each query cell, at least two distinct neighbor votes, same round-robin with a 48-pair per-cell cap |

Keep the original forward descriptor matching, temporal order and tie breaks. Rank 194 resolves each query against all of its voted landmarks before global landmark uniqueness. Rank 300 uses the original match ranking within each row-major cell and resolves uniqueness across cells. Use the first passing method per view and preserve all attempts that ran. Do not adjust the matching policy after examining any Phase 391C pixels or outputs.

Keep the same CPU SIFT and PyCOLMAP wheel, fixed trained intrinsics, seeded LO-RANSAC and pose refinement, positive inlier depths, 50 inliers, 25% inlier ratio, 4 px p95 reprojected inlier error, four occupied cells and 15% minimum span in both image axes. The legacy import preserves the three-thread environment requests. Save per-attempt ordered query IDs, landmark IDs, vote counts, matched coordinates, original intrinsics, raw pose and inlier mask in private evidence. The audit arrays do not feed the verdict. Protect the source map and database hashes before and after execution. Require all 15 development poses to pass before producing the Phase 392 companion pack. The initial 255-camera Room gate retains its incomplete disposition.

## Reproduction

Use the original Python 3.11 CPU SIFT environment and the pinned PyCOLMAP wheel. Launch only after freezing this source and contract.

```sh
d=Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration/phase291_320
p="$PWD/results/phase291-320"
umask 077
python "$d/localize_phase391c_room_dev.py" \
  --work "$p/phase326-room-20261209-203629" \
  --images ../../Scenes/360_v2/room/images_2 \
  --manifest "$d/phase325_room_metadata_split.json" \
  --wheel "$PYCOLMAP_WHEEL" \
  --parent "$p/phase391b-room-dev-20261211-104655.json" \
  --out "$p/phase391c-room-dev-$(date -u +%Y%m%d-%H%M%S).json"
```

[Primary localization contract](PHASE391_ROOM_251_DEV_LOCALIZATION_CONTRACT.md) · [Previous fallback](PHASE391B_ROOM_DEV_FALLBACK_CONTRACT.md)
