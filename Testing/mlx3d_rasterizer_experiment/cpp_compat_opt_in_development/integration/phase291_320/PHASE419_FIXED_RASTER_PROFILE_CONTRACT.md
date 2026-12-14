# Phase 419 · Kitchen fixed filter raster backward attribution

Both Phase 417 Kitchen states qualified for raster backward attribution. Room instead qualified for loss and image VJP in Phase 418. Limit this measurement to Kitchen. Preserve all defaults and historical evidence. This is checkout instrumentation only.

## Frozen method

- Authenticate the Phase 417 supervisor, worker, scripts, dispatch and checkpoint fields and bytes. Reuse its complete fixed-forward, compact-backward and subgroup tile path. Retain 42 observed tile dispatches and 56 ordered filter pairs, including the detached probes. Repeat two warmups before each group of 12 synchronized full updates and five separately fenced diagnostics per state.
- During the existing fenced raster backward span, observe the actual shape factors kernel, per-tile partials kernel, packed-key argsort, fixed-order row reduction kernel and clamped-covariance VJP when that path is active. Fences are local to that diagnostic call. Inputs arrive materialized at each measured subspan. Key construction, clamped-cotangent preparation, Python bookkeeping, and the synchronization before the conditional fallback are outside these subspans. The clamped VJP can charge a separately materialized forward pass. Subspans and their enclosing spans overlap and are non-additive.
- Require the same native loss, RGB, detached image cotangent, five parameter gradients, all 19 decoded state fields and entire post-update checkpoint bytes. Persist exact callbacks and known Phase 417 input/output identities. Complete-step samples never run the substage hooks.
- A common leading substage supports routing when its median is at least 1.10× the runner-up and 10% of the complete step, with p90 at most 1.30× its median, in both states. For tile dominance, inspect per-tile coverage and partial traffic while preserving the fixed reductions. For order or reduce dominance, inspect sorted interval lookup and row traversal while preserving sum order. Mixed evidence stays workload-specific.
- Keep the shared M4 single-worker lease, 15% admission ceiling, two confirmations separated by at least two seconds, 20% minimum free memory, 6 GiB cache cap, 13 GiB live-plus-cache cap and two-million interaction/replay bounds. Exclude source, development and final pixels. Keep private evidence on the host.
- Apply Phase 412 worker detection, clean thermal status, periodic out-of-clock host checks and four-second settling. Busy admission is incomplete. Stop on instability, numerical or resource violations. Leave failed evidence intact.

## Reproduction

From Phases/active use the same pinned environment and sibling private evidence as Phase 417 with its 090904 receipt. The native command requires an independently reviewed preflight, frozen sources and lead queue clearance.

```sh
umask 077
d=Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration
p="$PWD/results/phase291-320"
export KITCHEN_PHASE369_PREPARED="$p/phase369-fresh-directional-kitchen-20261209-173744"
export PHASE380_ROOM_FIXTURE="$p/phase380-fresh-directional-room-20261209-181200"
export PHASE384_P383_REPORT="$p/phase383-projection-20261211-081114.json"
export PHASE388_P387_REPORT="$p/phase387-three-lane-20261211-093000.json"
scene=kitchen
phase=419
run_id="$(date -u +%Y%m%d-%H%M%S)"
python -B "$d/run_phase419_fixed_raster_profile.py" --scene "$scene" --cpu-preflight --out "$p/phase$phase-$scene-cpu-$run_id.json"
python -B "$d/run_phase419_fixed_raster_profile.py" --scene "$scene" --attest-m4 --out "$p/phase$phase-$scene-$run_id.json"
```
