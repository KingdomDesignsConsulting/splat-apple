# Phases 417 and 418 · Fixed filter training attribution

Reprofile the Phase 409 fixed horizontal and vertical forward filters with the Phase 387 compact pullback and the Phase 401 subgroup tile implementation. Use checkout instrumentation on the original Phase 383 active and ordinary states after installed qualification in Phases 415 and 416. Phase 417 covers Kitchen and Phase 418 covers Room independently. Preserve all qualified baselines and the default routes.

## Frozen method

- Authenticate earlier Phase 407 or 408 profile workers, paired Phase 410 or 411 measurements and installed Phase 416 or 415 receipts. Compare exact outputs to the previous profile. Archived timings are historical context only. New measurements are unpaired and include dispatch observation overhead.
- Check 42 actual subgroup tile calls and 56 ordered horizontal and vertical axis pairs per scene, including 14 detached probes. Check dispatch counts around every update outside its timer. Use Phase 412 admission and periodic checks for known GPU workers. Unrelated builds, test directories and controller wrappers do not veto admission.

- One fresh worker per scene, ordinary and active states. Each state uses two warmups before 12 synchronized complete updates and two warmups before five independently fenced diagnostics. Reopen the same state for every update. Require exact loss, RGB, five gradients and detached loss cotangent where measured. Both paths must match all 19 fields and whole checkpoint bytes.
- Report median and p90 for full updates, loss plus image VJP and raster backward. A routing leader must lead the observed stages, reach 10% of the complete median and have p90 no higher than 1.30 times its median. Require agreement across both states for a scene-wide leader. Otherwise retain mixed or inconclusive results. Overlapping fences change synchronization. Do not infer speedup by subtraction.
- Use the shared serial lease and legacy checks, 15% ceiling for two consecutive readings at least two seconds apart, 20% free memory minimum, clean thermal status, bounded retries, four-second settling, 6 GiB cache, 13 GiB observed active plus cache and two-million interaction and replay bounds. Monitor host conditions outside timed intervals at state boundaries and during repeated updates. Abort on instability, nonfinite state, failed checks or resource exceptions. Busy admission is incomplete. Keep original evidence and all private inputs local.

## Reproduction

From Phases/active use the pinned splat_apple M4 Python 3.13.15, macOS 26.7.3 arm64, MLX and MLX-Metal 0.32.4, MLX3D 0.3.0. Resolve prior 398, 401, 402, 407, 408, 410, 411, 415 and 416 receipts beside the Phase 383 report. Choose kitchen and 417 first, then room and 418. Each native launch requires preflight, independent review and lead queue clearance.

```sh
umask 077
d=Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration
p="$PWD/results/phase291-320"
export KITCHEN_PHASE369_PREPARED="$p/phase369-fresh-directional-kitchen-20261209-173744"
export PHASE380_ROOM_FIXTURE="$p/phase380-fresh-directional-room-20261209-181200"
export PHASE384_P383_REPORT="$p/phase383-projection-20261211-081114.json"
export PHASE388_P387_REPORT="$p/phase387-three-lane-20261211-093000.json"
scene=kitchen
phase=417
run_id="$(date -u +%Y%m%d-%H%M%S)"
python -B "$d/run_phase417_fixed_filter_profile.py" --scene "$scene" --cpu-preflight --out "$p/phase$phase-$scene-cpu-$run_id.json"
python -B "$d/run_phase417_fixed_filter_profile.py" --scene "$scene" --attest-m4 --out "$p/phase$phase-$scene-$run_id.json"
```
