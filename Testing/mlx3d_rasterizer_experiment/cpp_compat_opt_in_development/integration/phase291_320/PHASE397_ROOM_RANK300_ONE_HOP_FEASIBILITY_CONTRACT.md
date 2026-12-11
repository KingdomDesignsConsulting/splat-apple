# Phase 397 · Room rank-300 training-only support feasibility

Room is at 14 of 15 development poses after Phase 396. Its rank-300 pose still fails. Test whether the previously screened training-only two-view hypotheses gain useful spatial support by incorporating one hop through the original verified feature graph. Only frozen sparse geometry and the immutable training SQLite database may be read. This task opens zero training, development or final images, makes no map or SQLite changes and scores no development pose. Scratch coordinates exist only in RAM and output is aggregate counts.

## Frozen inputs and candidate

Use the Phase 396 composite receipt and its unchanged 251-camera training map, the 255-name training-only database and frozen Phase 325 roles. Rank 300's proxy remains the independent training-camera bracket of metadata ranks 299 and 301, computed by polar rotation interpolation and linear world-space center interpolation. Twelve registered training cameras lie within 25° of the proxy. The in-raster original map has 1,619 points, 1,500 in the bottom-right grid cell. The 1,611 total in the frozen Phase 396 contract was a summation error. The per-cell counts reproduce from an independent quaternion-midpoint projection.

1. **Strong edges.** Use the Phase 396 audit rule on frozen verified two-view rows. Demand that both features be untracked, both cameras registered, and at least one endpoint among the 12 training anchors. Require 1.5° minimum ray separation, positive depth and at most 2 native pixels reprojection error in both source cameras. The fixed 985 edges use 1,810 feature identities across 35 cameras. Hash of the sorted canonical image/feature edge list is `675d7aa9df5a238bf4ec652a587c5dc40d54ac0bd27c8bcde5145f6614aa90f6`.
2. **Distinct extension.** Include each verified, untracked-to-untracked edge between registered images that connects directly to an exact original strong-edge feature identity. The far endpoint of an added edge cannot qualify further edges. A near-coincident camera can add an observation even if this one added edge lacks standalone parallax. Every expanded component still contains a strong edge satisfying the two-view parallax and geometry checks. The fixed 2,812 new edges have SHA-256 `52f8f6b085877391ad788ad0f32ed3ccab1790494b54ca8e5ce95c6336574958`. Abort if either graph identity differs.
3. **One fit per unique component.** Treat a training image ID and original feature row as a vertex. Form undirected connected components, reject any component containing two feature rows from the same image, and require at least three distinct cameras per remaining component. Solve the equal-weight least-squares perpendicular ray-distance problem with fixed intrinsics and original camera poses. Reject if the smallest normal-matrix eigenvalue is at most one millionth of the largest, any source depth is nonpositive or reprojection exceeds 2 native pixels at any observation. Fit the original strong-edge comparator using the same rules. Project each passing unique track into the native bracket raster and report counts by 4×4 cell.

## Feasibility decision

The expansion is **supportive** only if it gains at least 15 accepted in-raster tracks outside the existing dominant cell and has at least five accepted tracks in each of at least three non-dominant cells. Both requirements are relative to this scratch test's fixed training proxy and strong-edge comparator (10 in-raster tracks, one outside the dominant cell). These are headroom heuristics for whether a map change is worth a separate qualification. A supportive outcome does not pass rank 300 and does not authorize a replacement map. An insufficient outcome closes the frozen one-hop variant and leaves the 14-of-15 development gate blocked. Any later repaired map requires new provenance and rechecks of all 15 development poses against the existing acceptance rules.

## CPU reproduction

Use the pinned Python 3.11, NumPy 2.4.6 and PyCOLMAP 3.13.0 CPU environment. Append `--preflight-only` to authenticate both graphs and reference geometry without expanded-track fitting. Freeze the source and contract before interpreting the expanded fit. Keep raw input references private and verify original digests before and after.

```sh
d=Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration/phase291_320
p="$PWD/results/phase291-320"
umask 077
python -B "$d/audit_phase397_room_rank300_one_hop.py" \
  --work "$p/phase326-room-20261209-203629" \
  --manifest "$d/phase325_room_metadata_split.json" \
  --parent "$p/phase396-room-rank194-20261211-222229.json"
```

[Phase 396 rank-194 contract](PHASE396_ROOM_RANK194_TRAINING_POSE_POOL_CONTRACT.md) · [Original Room gates](PHASE391_ROOM_251_DEV_LOCALIZATION_CONTRACT.md)
