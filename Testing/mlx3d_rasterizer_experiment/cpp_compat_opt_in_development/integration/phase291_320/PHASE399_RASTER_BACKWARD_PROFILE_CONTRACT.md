# Phase 399 · Kitchen deterministic raster backward attribution

The compact objective's Kitchen ordinary state made raster backward the clearer investigation target in Phase 398. Active Kitchen was effectively tied between the loss and raster backward spans. Use the exact two Phase 398 Kitchen starts to identify where deterministic backward work occurs. This measurement changes no algorithm and provides no speed claim.

## Gates and scope

- Authenticate the Phase 398 Kitchen supervisor and its checkpoint bytes. Reuse the pinned Phase 387 objective and Phase 384 fixture, camera and stage proving code. Keep two warm repeats, 12 synchronized uninstrumented complete steps and five separately fenced diagnostics per state.
- During the existing fenced raster backward span, observe the actual shape factors kernel, per-tile partials kernel, packed-key argsort, fixed-order row reduction kernel and clamped-covariance VJP when that path is active. Fences are local to that diagnostic call. Inputs arrive materialized at each measured subspan. Key construction, clamped-cotangent preparation, Python bookkeeping, and the synchronization before the conditional fallback are outside these subspans. The clamped VJP can charge a separately materialized forward pass. Subspans and their enclosing spans overlap and are non-additive.
- Require the same native loss, RGB, detached image cotangent, five parameter gradients, all 19 decoded state fields and entire post-update checkpoint bytes. Persist exact callbacks and known Phase 398 input/output identities. Uninstrumented complete-step samples never run the substage hooks.
- A common leading substage supports routing when its median is at least 1.10× the runner-up and 10% of the complete step, with p90 at most 1.30× its median, in both states. For tile dominance, inspect per-tile coverage and partial traffic while preserving the fixed reductions. For order or reduce dominance, inspect sorted interval lookup and row traversal while preserving sum order. Mixed evidence stays workload-specific.
- Keep the shared M4 single-worker lease, 15% admission ceiling, two confirmations separated by at least two seconds, 20% minimum free memory, 6 GiB cache cap, 13 GiB live-plus-cache cap and two-million interaction/replay bounds. Exclude source, development and final pixels. Keep private evidence on the host.

## Reproduction

From `Phases/active` with the pinned `splat_apple` environment:

```sh
d=Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration
p="$PWD/results/phase291-320"
export KITCHEN_PHASE369_PREPARED="$p/phase369-fresh-directional-kitchen-20261209-173744"
export PHASE380_ROOM_FIXTURE="$p/phase380-fresh-directional-room-20261209-181200"
export PHASE384_P383_REPORT="$p/phase383-projection-20261211-081114.json"
export PHASE388_P387_REPORT="$p/phase387-three-lane-20261211-093000.json"
export PHASE399_P398_KITCHEN_REPORT="$p/phase398-kitchen-20261211-223753.json"
run_id="$(date -u +%Y%m%d-%H%M%S)"
umask 077
python -B "$d/run_phase399_raster_backward_profile.py" --cpu-preflight --out "$p/phase399-cpu-$run_id.json"
python -B "$d/run_phase399_raster_backward_profile.py" --attest-m4 --out "$p/phase399-kitchen-$run_id.json"
```

[Compact profile](PHASE398_COMPACT_LOSS_PROFILE_RESULTS.md) · [Original profile](PHASE384_385_OVERNIGHT_RESULTS.md)
