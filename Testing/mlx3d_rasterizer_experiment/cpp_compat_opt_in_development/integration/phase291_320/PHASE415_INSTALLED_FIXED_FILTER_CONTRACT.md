# Phase 415 · Installed fixed-filter Room recovery

Authenticate the [private Phase 414 wheel](PHASE414_FIXED_FILTER_WHEEL_RESULTS.md) and CPU audit, independently reviewed Phase 412/413 qualification and the pinned Phase 405 control. In a fresh offline installation use an empty consumer directory and observe the provenance of all project imports. No fallback to checkout modules. Keep the original installed entry points intact.

## Acceptance

- One fresh native training worker. Invoke the explicit 0.5.0.dev414 opt-in from the authentic Phase 388 step-117 Room prefix for 124 updates to step 241. Require edits 120 and 240, exact exposure sequence, directional work and pullbacks, signed loss, RGB and five gradients on steps 118–121 and 237–241, all 19 checkpoint fields and the whole endpoint. Match prior compact and subgroup controls on the 384 × 256 prepared training fixture.
- Require each of the 124 backward calls to consume the qualified subgroup tile kernel. Verify actual horizontal then vertical dispatch with the fixed payload and pinned shader hashes, one provision per axis, and vertical consumption of the horizontal output. Require per-update allocator samples and periodic host checks.
- Admit a separate installed corrected preview worker. Match the frame, decoded RGB and PNG bytes. Use the normal CPU exporter and require exact five-field parameter parity and byte-identical Phase 405 PLY. This qualifies the installed restart, export and preview on this fixture only.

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
export PHASE414_P412_REPORT="$p/phase412-kitchen-20261214-083443.json"
export PHASE414_P413_REPORT="$p/phase413-room-20261214-084636.json"
export PHASE415_P414_REPORT="$p/phase414-fixed-installed-cpu-20261214-085022.json"
export PHASE415_WHEEL="$p/phase414-fixed-wheel-20261214-085022/splat_apple_prepared_workflow-0.5.0.dev414-py3-none-macosx_26_0_arm64.whl"
export PHASE415_P405_REPORT="$p/phase405-room-native-20261214-071644.json"
run_id="$(date -u +%Y%m%d-%H%M%S)"
python -B "$d/run_phase415_installed_fixed_filter.py" --cpu-preflight --out "$p/phase415-cpu-$run_id.json"
python -B "$d/run_phase415_installed_fixed_filter.py" --attest-m4 --out "$p/phase415-room-$run_id.json"
```
