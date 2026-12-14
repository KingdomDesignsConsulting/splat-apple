# Phase 416 · Installed fixed-filter Kitchen fresh start

Require independent acceptance of the Phase 415 installed Room run and Phase 414 isolated wheel. Install the identical private wheel offline in a fresh isolated environment. Use the unmodified explicit installed entry point and an empty consumer directory with verified project import origins. No resume. Preserve the [Phase 406 installed subgroup control](PHASE406_INSTALLED_KITCHEN_RESULTS.md) and all six Phase 393 controls.

Use Kitchen seed 20403, 4,096 start, 255 training views, 640 × 480. Require 600 actual subgroup backward uses with 600 ordered horizontal and vertical filter pairs, pinned shader identities, the authenticated exposure order including both sampler wraps, edits after 120, 240, 360, 480 and 600, all directional and pullback records, final loss, internal preview frame, descriptor and all 19 fields with byte-exact checkpoint 0e57280d0ddc0563b0d5cf79710de6be0dd735f0d1d57da3d84288f0d49db629. Compare retained signed samples with Phase 406 where available. No same-seed Phase 393 signed intermediate oracle. No public preview, performance, quality or cross-device claim.

Monitor the allocator at each update and require host samples every 20 steps through 600. Use the existing exclusive machine-wide lease, inherited child ownership and competing process checks including Triangle testing. One worker at a time. Require two consecutive utilization readings ≤15% at least two seconds apart, resetting on busy, free system memory ≥20%, clean thermal status, four-second settling and bounded retries. Retain the 6 GiB cache, 13 GiB observational active plus cache ceiling, two-million interaction and replay bounds and 240-second installed or training CLI timeout. Monitor live memory and thermal state during long runs. Stop on nonfinite state, resource failure or instability. Preserve failures and classify contention as incomplete. No raw, development or final image reads.

## Reproduction

Use Phases/active and the pinned M4 splat_apple environment on macOS 26.7.3 arm64, CPython 3.13.15, MLX and MLX-Metal 0.32.4 and MLX3D 0.3.0. Keep commands, reports and artifacts private. Each native campaign requires independent preflight review and lead queue clearance.

```sh
umask 077
d=Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration
p="$PWD/results/phase291-320"
export PHASE414_P412_REPORT="$p/phase412-kitchen-20261214-083443.json"
export PHASE414_P413_REPORT="$p/phase413-room-20261214-084636.json"
export PHASE415_P414_REPORT="$p/phase414-fixed-installed-cpu-20261214-085022.json"
export PHASE415_WHEEL="$p/phase414-fixed-wheel-20261214-085022/splat_apple_prepared_workflow-0.5.0.dev414-py3-none-macosx_26_0_arm64.whl"
export PHASE416_P415_REPORT="$p/phase415-room-20261214-085203.json"
export PHASE416_P406_REPORT="$p/phase406-kitchen-native-20261214-073909.json"
export PHASE406_P393_TRAIN_REPORT="$p/phase393-kitchen-training-20261211-222706-readback-retry.json"
export PHASE393_KITCHEN_SEED="$p/phase393-kitchen-seed20403-20261211-222259"
run_id="$(date -u +%Y%m%d-%H%M%S)"
python -B "$d/run_phase416_installed_kitchen_filter.py" --cpu-preflight --out "$p/phase416-cpu-$run_id.json"
python -B "$d/run_phase416_installed_kitchen_filter.py" --attest-m4 --out "$p/phase416-kitchen-$run_id.json"
```
