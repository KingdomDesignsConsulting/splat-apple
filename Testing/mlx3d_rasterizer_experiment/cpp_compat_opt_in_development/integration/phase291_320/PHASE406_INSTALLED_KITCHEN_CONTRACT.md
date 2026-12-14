# Phase 406 installed Kitchen fresh start

Test whether the private Phase 404 opt-in wheel verified in [Phase 405](PHASE405_INSTALLED_SUBGROUP_TILES_RESULTS.md) preserves the [Phase 393 second-seed trajectory](PHASE393_KITCHEN_SECOND_SEED_RESULTS.md) on a fresh installed run. Baseline 86ce50cd1d8b872afd10a8d7b4f3c6fd729f115c. Keep release defaults unchanged.

## Predeclared gates

- Authenticate Phase 393 seed 20403 fixture fe0d1ee0038510e89e8dc089d00b07d8ba5d4e0a640e1c23ba113620982de3ca and six-worker retry e768794adbdc78ffe3e6248f674846abea94b60f91c074a2f5bdd16a825c5d37. Preserve the earlier failure. Use the same 4,096-start, 255-camera, 640 × 480 prepared training inputs, sampler, population policy, optimizer and schedule. No raw, development or final image reads.
- Authenticate the Phase 405 supervisor fe543544f016656fcb96f71776dd2218212421b37b70dee8c5465c7cdbb2be2d and isolated CPU qualification. Install wheel cf4e257150d466a115a1659933c133b69626db9b882065ea6d1f1151e71c2f90 offline in a fresh private environment. Require installed project origins, pinned shader and header, one candidate provision and use of that kernel in all 600 backward calls with zero mismatches.
- One fresh worker, explicit mlx_gs.prepared_train_subgroup_tiles with telemetry, no resume. Require exact 600 camera exposures including wraps at steps 256 and 511, five edits at multiples of 120, all 19 active and pullback steps, final loss hash, internal preview frame and exact 19-field step-600 checkpoint bytes 0e57280d0ddc0563b0d5cf79710de6be0dd735f0d1d57da3d84288f0d49db629. No intermediate signed-output oracle, independent public preview, performance or quality claim.
- Use the existing machine-wide exclusive lease, inherited ownership and legacy process checks. Require two consecutive readings at most 15% at least two seconds apart, reset on busy, bounded admission and four-second settling. Check clean thermal state and at least 20% free memory at admission and every 20 updates through 600. Keep the 6 GiB cache, per-step 13 GiB observed active plus cache ceiling and two-million interaction and replay bounds. Stop on failed checks, instability or nonfinite state. Installed CLI timeout 240 seconds. Preserve failures. Contention is incomplete.

## Reproduction

Use the active checkout and pinned M4 macOS 26.7.3 arm64 splat_apple Python 3.13.15 with MLX and MLX-Metal 0.32.4 and MLX3D 0.3.0. Keep all output private. Run native only after CPU pass, independent review and queue clearance.

```sh
umask 077
r="$PWD/results/phase291-320"
export PHASE405_P403_REPORT="$r/phase403-kitchen-20261211-230547.json"
export PHASE405_P403_REPORT_SHA256=f3e9a6954a14a45996b90266c2cf722fe9401e93a07f9975832397f5c93b8568
export PHASE405_P404_REPORT="$r/phase404-subgroup-installed-cpu-20261214-071433.json"
export PHASE405_P404_REPORT_SHA256=4c41711554a3d5cf355a730a211e632c999ffe24ff84f8c0c95005c16985f7f1
export PHASE405_WHEEL="$r/phase404-subgroup-wheel-20261214-071433/splat_apple_prepared_workflow-0.5.0.dev404-py3-none-macosx_26_0_arm64.whl"
export PHASE406_P405_REPORT="$r/phase405-room-native-20261214-071644.json"
export PHASE406_P393_TRAIN_REPORT="$r/phase393-kitchen-training-20261211-222706-readback-retry.json"
export PHASE393_KITCHEN_SEED="$r/phase393-kitchen-seed20403-20261211-222259"
i=Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration
id="$(date -u +%Y%m%d-%H%M%S)"
python -B "$i/run_phase406_installed_kitchen.py" --cpu-preflight --out "$r/phase406-kitchen-cpu-$id.json"
python -B "$i/run_phase406_installed_kitchen.py" --attest-m4 --out "$r/phase406-kitchen-native-$id.json"
```
