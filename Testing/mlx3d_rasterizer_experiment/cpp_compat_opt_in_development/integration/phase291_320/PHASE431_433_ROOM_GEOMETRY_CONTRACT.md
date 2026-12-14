# Phases 431–433 · Room training geometry near the missing bracket

Use only the frozen Phase 326 sparse geometry, immutable training-only SQLite, split metadata, prior provenance records and Phase 396/397 receipts. Verify the original map, database, roles, worker source, PyCOLMAP wheel and loaded extension. Use exactly the [Phase 397 graph](PHASE397_ROOM_RANK300_ONE_HOP_FEASIBILITY_CONTRACT.md), its camera intrinsics and registered poses. Read zero images across all roles. Keep all tracks and coordinates in memory and emit aggregate counts only. No map writes, candidate pose, matching against development data or development scoring. The 14/15 development gate stays blocked even with supportive evidence.

## Phase 431 · Component inventory

Reproduce both graph hashes, the reference raster, all strong and expanded counts and all 16 cells of each accepted-track grid from Phase 397 receipt `e153bea72d1bc1c1a73cdd91c3413bd4ee3c29303d986cb964fc6b9285b4b76f`. Independently traverse sorted connected components. Reject repeated cameras and require at least three distinct registered views, including a frozen strong edge (1.5° parallax floor). Fit the unchanged perpendicular-ray least-squares system with smallest eigenvalue strictly greater than one millionth of the largest, finite geometry, positive depth and maximum 2 native pixels per observation. Report rejection reasons by track size and count rejected expanded components with four or more distinct views. Stop on any comparator discrepancy.

## Phase 432 · One omission

Keep all 103 surviving expanded tracks. Consider only previously rejected conflict-free components with four or more views. Try each single omission. The induced remaining graph must stay connected, retain an original strong edge and have at least three distinct cameras. Apply all original fit tests to every retained observation. Require a positive-depth, finite omitted projection with error strictly above 2 pixels. Accept only components with exactly one such omission, irrespective of projection cell. Never split an original component into multiple additions. Track connectivity, refit and withheld-error failures per attempted omission, plus ambiguity and unique recovery per component.

Use the fixed 299/301 midpoint and 4×4 native raster. Compare to the Phase 397 expanded grid (46 in-raster, 14 outside the dominant bottom-right cell). Support requires **at least 15 additional tracks outside cell 15** and **at least five total tracks in each of three or more other cells**. Failure closes this omission rule.

## Phase 433 · Bracket sensitivity

Freeze all accepted tracks. Repeat projection at 25%, 50% and 75% between training cameras 299 and 301 by the Phase 396 polar rotation and linear center method. Repeat each comparison against the same Phase 397 expanded tracks reprojected at that weight. Also count only tracks landing in the same in-frame cell at all three weights. Require the unchanged gain and breadth thresholds for all three views and the stable subset. No bracket, cell or track selection after observation. This is a sensitivity test even if Phase 432 fails. It cannot rescue a failed center condition.

## Reproduction

Use Phases/active, CPython 3.11.16, NumPy 2.4.6 and the original isolated PyCOLMAP 3.13.0 wheel package on PYTHONPATH. Set PYCOLMAP_WHEEL and PYCOLMAP_PACKAGES to its verified local paths. Use fresh private logs and receipts. Freeze the contract and script after preflight and independently review each analysis before advancing.

```sh
umask 077
set -C
d=Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration/phase291_320
p=results/phase291-320
export PYTHONPATH="$PYCOLMAP_PACKAGES:$d"
python -BsP "$d/audit_phase431_room_geometry.py" --phase 431 --preflight-only \
  --work "$p/phase326-room-20261209-203629" --manifest "$d/phase325_room_metadata_split.json" \
  --parent "$p/phase396-room-rank194-20261211-222229.json" \
  --receipt "$p/phase397-room-rank300-scratch-20261211-222916.json" --wheel "$PYCOLMAP_WHEEL"
```

For analysis remove `--preflight-only` and capture stdout as fresh private JSON. Use `--phase 432` and then `--phase 433`, adding `--previous "$PREVIOUS_RECEIPT" --previous-sha256 "$REVIEWED_SHA256"` for the preceding analysis each time. Each phase recomputes its predecessor and requires exact aggregate equality.
