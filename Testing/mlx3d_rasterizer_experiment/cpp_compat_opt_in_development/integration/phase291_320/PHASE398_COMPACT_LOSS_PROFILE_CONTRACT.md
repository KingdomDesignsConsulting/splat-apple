# Phase 398 · Compact-loss stage attribution

Phase 384 attributed the original v4 training step. This refresh measures the frozen Phase 387 compact loss from the same authenticated Kitchen and Room active/ordinary states. The experiment reuses Phase 384's complete update stopwatch and independently fenced diagnostic functions without modifying them. It is a bottleneck ranking experiment. The archived Phase 384 timings provide context and the Phase 387 archive authenticates the route.

## Method and routing

- Run Kitchen first. Room is a separate scene job and may follow for cross-scene confirmation if admitted. Keep two warm repeats, 12 synchronized uninstrumented complete steps and five independently fenced diagnostic steps per state. Provision the immutable compact filters once before timing.
- Require the detached image cotangent to reproduce the actual training cotangent. Reopen the independently retained checkpoint state and require exact loss, RGB, all five gradients, all 19 optimizer/checkpoint fields and whole checkpoint bytes for both the uninstrumented and instrumented paths.
- Report loss-plus-image-VJP and raster-backward medians and p90 by camera. The larger of those stages can guide the next investigation when it also leads the sampled stages in both modes, reaches at least 10% of the complete-step median, and has p90 at most 1.30× its median. Otherwise record mixed or inconclusive attribution. The diagnostic spans overlap and change synchronization. A routing decision does not establish a speedup or indicate the fraction of runtime a future optimization will recover.
- Keep the serial shared M4 permit and 15% admission ceiling, two consecutive qualifying readings separated by at least two seconds, the existing 20% minimum free memory, 6 GiB MLX cache ceiling, 13 GiB live-plus-cache cap and two-million interaction/replay limits. Preserve each scene's outcome separately. Raw targets and artifacts remain private.

## Reproduction

Run from `Phases/active` in the pinned `splat_apple` Python environment.

```sh
d=Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration
p="$PWD/results/phase291-320"
export KITCHEN_PHASE369_PREPARED="$p/phase369-fresh-directional-kitchen-20261209-173744"
export PHASE380_ROOM_FIXTURE="$p/phase380-fresh-directional-room-20261209-181200"
export PHASE384_P383_REPORT="$p/phase383-projection-20261211-081114.json"
export PHASE388_P387_REPORT="$p/phase387-three-lane-20261211-093000.json"
run_id="$(date -u +%Y%m%d-%H%M%S)"
umask 077
python -B "$d/run_phase398_compact_loss_profile.py" --cpu-preflight --out "$p/phase398-cpu-$run_id.json"
python -B "$d/run_phase398_compact_loss_profile.py" --attest-m4 --scene kitchen --out "$p/phase398-kitchen-$run_id.json"
```

For the independent Room profile use `--scene room` and a new Room output path.

[Original profile](PHASE384_385_OVERNIGHT_RESULTS.md) · [Compact-loss qualification](PHASE387_THREE_LANE_LOSS_RESULTS.md)
