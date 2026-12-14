# Phases 434 and 435 · Room support from separate training cameras

Phase 433 found insufficient spatial support from single omissions. Test a distinct geometry source. Reserve all 12 registered training cameras within 25° of the frozen 299/301 midpoint for validation. Form candidate tracks exclusively from the 239 other registered training cameras. These are separate training-camera observations within an existing reconstruction. The poses, calibration, database verification and exclusion masks share the historical mapping pipeline. This is a geometry feasibility test, with no claim of statistical independence or development quality.

Use the same authenticated training-only geometry, reconstruction, immutable database, split and receipt chain as Phase 431. Read original 2D point coordinates, track membership and verified two-view pairs only, plus the unchanged provenance and membership audits. Do not read descriptor payloads, image pixels of any role, development features or final targets. No feature extraction, pose estimation, scoring, map writes or SQLite changes. Emit counts and hashes only.

## 434 · Source screen

Use the Phase 396 strong two-view screen on registered pairs entirely outside the reserved set. Both observations must be untracked. Require at least 1.5° of ray separation, positive depth, and at most 2 native pixels reprojection error per observation. Form connected components over all these verified strong edges. Discard whole components touching any feature identity from the Phase 397 strong or one-hop graph. Discard repeated cameras. Fit once per component using Phase 431 perpendicular-ray least squares with the same eigenvalue, finite geometry, positive depth and 2-pixel gates on every source observation. No pruning, splitting, refitting or growth from a newly accepted observation.

The resulting projection grid is an optimistic upper bound. Two-view hypotheses may enter this bound only. They do not count as accepted validation tracks. Retain the aggregate edge fingerprint, component and view counts, and the midpoint 4×4 grid. Require independent review before running Phase 435.

## 435 · Validation only

Recompute and match the entire source summary and graph identity. Keep positions fixed. Accept only direct verified links from the fitted component to untracked observations in the reserved 12 cameras outside the Phase 397 graph. Collapse repeated links to one observation. Reject every component sharing a held-out observation with another fitted component, and reject multiple distinct observations in the same held-out camera. Require at least one distinct reserved camera, at least three cameras total, positive depth, finite projection and at most 2 native pixels error in **every** linked held-out observation. Do not choose the most favorable observation. Do not refit using held-out observations.

Report direct edge counts, surviving distinct held-out observations, per-camera count distribution and pooled 4×4 in-frame observations in the reserved cameras. These pooled projections are diagnostic only. For the spatial decision use each validated component once at the unchanged midpoint. Add disjoint tracks only to the Phase 397 expanded grid, excluding Phase 432 additions. Require a gain of at least 15 outside the bottom-right cell and at least five total tracks in each of three other cells. Run the diagnostic even if the upper bound fails. Neither outcome changes the 14/15 development gate or authorizes map changes.

## Reproduction

Use the [Phase 431 environment](PHASE431_433_ROOM_GEOMETRY_CONTRACT.md), variables and fresh private files from Phases/active. Freeze source and contract after preflight.

~~~sh
umask 077
set -C
python -BsP "$d/audit_phase434_room_holdout.py" --phase 434 --preflight-only \
  --work "$p/phase326-room-20261209-203629" --manifest "$d/phase325_room_metadata_split.json" \
  --parent "$p/phase396-room-rank194-20261211-222229.json" \
  --receipt "$p/phase397-room-rank300-scratch-20261211-222916.json" \
  --history "$p/phase433-room-geometry-20261214-091856.json" --wheel "$PYCOLMAP_WHEEL"
~~~

For the source screen remove `--preflight-only` and capture stdout as a fresh private JSON file. For the held-out diagnostic use `--phase 435` and add `--previous "$PHASE434_RECEIPT" --previous-sha256 "$REVIEWED_SHA256"`. Keep both commands and logs private.
