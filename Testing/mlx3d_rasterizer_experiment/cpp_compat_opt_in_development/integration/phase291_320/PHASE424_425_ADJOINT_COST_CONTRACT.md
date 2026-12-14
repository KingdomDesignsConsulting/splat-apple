# Phase 424 Room and Phase 425 Kitchen · Paired fixed adjoint cost

Use only a globally exact Phase 423 accumulation order and the original Phase 401 subgroup renderer in both arms. Compare Phase 409 forward with compact Phase 387 convolution pullback against the identical forward with the selected Phase 423 input adjoint. Keep every qualified source and installed artifact intact.

## Preregistered gates

Use the authenticated Phase 383 active and ordinary states bound by Phases 410, 411, 417 and 418. Compare isolated and actual image cotangent, loss, RGB, five gradients, optimizer, header, all 19 tensors and whole checkpoint bytes. Every numerically failed state skips timing and preserves evidence. Stop expansion after a numerical or worker failure.

Use the Phase 410 paired clock. Provision both sets of immutable filters outside timing. Before each synchronized full step materialize the exact starting state. Alternate arms for two warmup pairs and twelve measured pairs per state. Verify signatures each time. For an exact scene require 60 actual tile dispatches, 64 forward horizontal and vertical pairs and 32 adjoint vertical and horizontal pairs, including detached checks. Record elapsed times, paired ratios, medians and p90. Require a median candidate/control ratio ≤0.98 in each state. Characterize Kitchen independently after numerical success in Room, even on a Room cost miss. No averaging across failed states. No sustained or release claim.

Use one isolated M4 worker per scene, Phase 412 scoped admission and periodic checks outside update clocks, inherited serial lease, two consecutive readings ≤15% at least two seconds apart, ≥20% free memory, clean thermal status, 6 GiB cache, 13 GiB active plus cache, two-million interaction and replay bounds and four-second settling. Stop on instability or resource exceptions. Busy admission is incomplete. No source, development or final images.

## Reproduction

Use the Phase 417 environment from Phases/active with fresh private paths. Bind the reviewed Phase 423 PASS before preflight. Run Room first. For Kitchen set scene=kitchen and phase=425. Each native run requires independent preflight review and lead clearance.

```sh
umask 077
d=Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration
p="$PWD/results/phase291-320"
export KITCHEN_PHASE369_PREPARED="$p/phase369-fresh-directional-kitchen-20261209-173744"
export PHASE380_ROOM_FIXTURE="$p/phase380-fresh-directional-room-20261209-181200"
export PHASE384_P383_REPORT="$p/phase383-projection-20261211-081114.json"
export PHASE388_P387_REPORT="$p/phase387-three-lane-20261211-093000.json"
export PHASE409_P407_REPORT="$p/phase407-kitchen-20261214-075803.json"
export PHASE409_P408_REPORT="$p/phase408-room-20261214-075803.json"
export PHASE410_P409_REPORT="$p/phase409-filter-20261214-080043.json"
export PHASE423_P417_REPORT="$p/phase417-kitchen-20261214-090904.json"
export PHASE423_P418_REPORT="$p/phase418-room-20261214-091147.json"
export PHASE424_P423_REPORT="$p/phase423-adjoint-20261214-092328.json"
export PHASE386_P384_KITCHEN_REPORT="$p/phase384-385-overnight-20261211-085550-kitchen-1.json"
export PHASE386_P384_ROOM_REPORT="$p/phase384-385-overnight-20261211-085550-continue-room-profile-1.json"
scene=room
phase=424
run_id="$(date -u +%Y%m%d-%H%M%S)"
python -B "$d/run_phase424_adjoint_cost.py" --scene "$scene" --cpu-preflight --out "$p/phase$phase-$scene-cpu-$run_id.json"
python -B "$d/run_phase424_adjoint_cost.py" --scene "$scene" --attest-m4 --out "$p/phase$phase-$scene-$run_id.json"
```
