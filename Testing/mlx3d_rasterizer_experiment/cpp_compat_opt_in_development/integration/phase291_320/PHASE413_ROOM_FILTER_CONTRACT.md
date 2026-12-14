# Phase 413 · Room fixed-filter cold recovery

Require reviewed [Phase 412 Kitchen qualification](PHASE412_KITCHEN_SUSTAINED_FILTER_RESULTS.md) for the unchanged Phase 409 forward filter, compact pullback and Phase 401 subgroup tile route. Use the same prepared Room fixture as Phase 388 (seed 38001, 4,096 start, 251 training cameras, 384 × 256). No change to initialization, exposure, optimizer, edits or loss. Checkout qualification only.

## Acceptance

- Three fresh workers with separate admissions. Run the fixed-filter route continuously from 0 to 241, then cold from the authenticated Phase 388 step-117 prefix through 241, then render a corrected preview from the cold endpoint on the pinned training camera.
- Require actual filter axes and subgroup dispatch on each of the 241 and 124 updates. Verify camera order, real edits at 120 and 240, directional activity and pullbacks, and signed loss, corrected RGB and five gradients around both edits. Compare the cold suffix to uninterrupted execution and archived reference evidence. Require all 19 state fields, full checkpoint bytes and preview descriptor against prior controls. Verify the public frame, decoded RGB and PNG against the original preview. No timing or quality claim.

Use the existing exclusive machine-wide lease, inherited child ownership and competing process checks including Triangle testing. One worker at a time. Require two consecutive utilization readings ≤15% at least two seconds apart, resetting on busy, free system memory ≥20%, clean thermal status, four-second settling and bounded retries. Retain the 6 GiB cache, 13 GiB observational active plus cache ceiling, two-million interaction and replay bounds and 240-second installed or training CLI timeout. Monitor live memory and thermal state during long runs. Stop on nonfinite state, resource failure or instability. Preserve failures and classify contention as incomplete. No raw, development or final image reads.

## Reproduction

Use Phases/active and the pinned M4 splat_apple environment on macOS 26.7.3 arm64, CPython 3.13.15, MLX and MLX-Metal 0.32.4 and MLX3D 0.3.0. Keep commands, reports and artifacts private. Each native campaign requires independent preflight review and lead queue clearance.

```sh
umask 077
d=Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration
p="$PWD/results/phase291-320"
export PHASE380_ROOM_FIXTURE="$p/phase380-fresh-directional-room-20261209-181200"
export PHASE385_PHASE380_REPORT="$p/phase380-directional-room-restart-20261209-181617.json"
export PHASE384_P383_REPORT="$p/phase383-projection-20261211-081114.json"
export PHASE389_P388_REPORT="$p/phase388-loss-restart-20261211-093717-retry.json"
export PHASE405_P390_REPORT="$p/phase390-installed-compact-20261211-101429.json"
export PHASE413_P412_REPORT="$p/phase412-kitchen-20261214-083443.json"
run_id="$(date -u +%Y%m%d-%H%M%S)"
python -B "$d/run_phase413_room_filter.py" --cpu-preflight --out "$p/phase413-cpu-$run_id.json"
python -B "$d/run_phase413_room_filter.py" --attest-m4 --out "$p/phase413-room-$run_id.json"
```
