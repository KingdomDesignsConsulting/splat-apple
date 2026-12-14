# Phase 405 installed Room subgroup-tiles qualification

This gate requires an authentic passing Phase 403 sustained Kitchen exactness, jitter and cost result, plus the passing Phase 404 offline, reproducible CPU wheel validation. The wheel must contain the pinned Phase 401 tile shader and Metal header, the explicit `mlx_gs.prepared_train_subgroup_tiles` module, and the identical 32 inherited Phase 390 files. Install that exact wheel in a fresh isolated environment with the same pinned dependencies and empty consumer working directory. Check that all project modules come from that installation.

Require the Phase 404 CPU audit to attest static kernel wiring. Only the following two fresh, serial M4 jobs can qualify native dispatch.

1. Run the explicit installed subgroup-tiles module for the 124 updates after the authentic Phase 388 Room step-117 prefix. Require every camera exposure and directional pullback/worklist event, both scheduled edits at steps 120 and 240, and loss, RGB and all five gradients at steps 118–121 and 237–241 to match the retained Room traces. Check the preview descriptor, all 19 decoded tensors, and entire step-241 checkpoint against the continuous compact-loss and archived installed Phase 390 controls and the original v4 result. In the isolated test environment only, observe the identity of the tile kernel returned from the installed candidate factory and its use in each actual deterministic backward call. The observer reads partial shapes and interaction counts without changing package files or dispatching additional GPU kernels. Check the shader/header digests, one factory provision, 124 uses of that exact kernel, and the original two-million interaction cap.
2. In a separately admitted installed process, render the corrected preview from the verified trained model. Match the Phase 380 and Phase 390 full PNG bytes, decoded RGB, float frame, and render interactions. The normal CPU PLY entry must preserve all five Gaussian parameter fields and match the archived Phase 390 binary export byte for byte.

Use the shared single-worker M4 lease, at least 20% free system memory at admission, two readings no higher than 15% separated by at least two seconds, four-second settling after each worker, 6 GiB MLX cache and 13 GiB observed active-plus-cache. The installed entry records allocator readings before and after training. The observer checks active plus cache after each update. At admission and steps 120, 140, 160, 180, 200, 220, 240 and 241, require at least 20% free memory and the pinned host’s clean pmset thermal, performance and CPU power report. Unknown output, warnings or unavailable probes stop the run. Each installed CLI has a 240-second timeout. The corrected preview uses the existing lease-first observed launcher and same limits. Retain native traces and pixel artifacts privately. The route qualifies only this isolated installed Room continuation, corrected preview and export. This gate makes no performance or integration claim.

## Reproduction

From `Phases/active` use the M4 macOS 26.7.3 arm64 `splat_apple` CPython 3.13.15 environment, MLX and MLX-Metal 0.32.4, MLX3D 0.3.0 and the pinned offline wheels. The frozen Phase 404 wheel has SHA-256 `cf4e257150d466a115a1659933c133b69626db9b882065ea6d1f1151e71c2f90`. Assign fresh private paths to `CPU_PREFLIGHT` and `NATIVE_REPORT`. The Phase 388 retry is the accepted Room control. Keep the initial attempt.

```sh
r="$PWD/results/phase291-320"
export PHASE380_ROOM_FIXTURE="$r/phase380-fresh-directional-room-20261209-181200"
export PHASE385_PHASE380_REPORT="$r/phase380-directional-room-restart-20261209-181617.json"
export PHASE384_P383_REPORT="$r/phase383-projection-20261211-081114.json"
export PHASE389_P388_REPORT="$r/phase388-loss-restart-20261211-093717-retry.json"
export PHASE405_P390_REPORT="$r/phase390-installed-compact-20261211-101429.json"
export PHASE405_P403_REPORT="$r/phase403-kitchen-20261211-230547.json"
export PHASE405_P403_REPORT_SHA256=f3e9a6954a14a45996b90266c2cf722fe9401e93a07f9975832397f5c93b8568
export PHASE405_P404_REPORT="$r/phase404-subgroup-installed-cpu-20261214-071433.json"
export PHASE405_P404_REPORT_SHA256=4c41711554a3d5cf355a730a211e632c999ffe24ff84f8c0c95005c16985f7f1
export PHASE405_WHEEL="$r/phase404-subgroup-wheel-20261214-071433/splat_apple_prepared_workflow-0.5.0.dev404-py3-none-macosx_26_0_arm64.whl"
i=Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration
python -B "$i/run_phase405_installed_subgroup_tiles.py" --cpu-preflight --out "$CPU_PREFLIGHT"
# Only after CPU PASS, independent review and lead authorization for the native queue
python -B "$i/run_phase405_installed_subgroup_tiles.py" --attest-m4 --out "$NATIVE_REPORT"
```
