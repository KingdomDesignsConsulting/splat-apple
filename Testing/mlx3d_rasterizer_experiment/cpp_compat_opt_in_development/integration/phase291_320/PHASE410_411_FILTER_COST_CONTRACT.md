# Phase 410 Kitchen and Phase 411 Room · Integrated filter test

Require the exact Phase 409 screen before either scene. Test one change to the subgroup route. A uses Phase 387 compact loss and B uses the fixed forward filter with its original compact pullback. Both arms use the Phase 401 subgroup tile kernel, common factors and reducer, same training inputs and original optimizer. No installed artifacts change.

## Preregistered gates

Use authentic Phase 383 active and ordinary fixed states on each scene with Phase 384 and Phase 387 witnesses. Check the isolated and actual image cotangent, loss, corrected RGB, five gradients, optimizer, header, 19 tensor fields and whole post-update checkpoint. Preserve mismatches. A failed numerical case cannot enter its timed comparison.

Reuse the Phase 386 paired clock. Prepare immutable filters once outside timing, warm up with two pairs and record 12 alternating pairs per case. Materialize each initial state before the clock and synchronize the complete step, including outputs and state. Require exact timed signatures throughout. Record measured medians, paired median and p90. For material benefit require median candidate/control ≤0.98 in every state of both scenes. A cost miss in one scene still warrants the independent second-scene characterization when numerically exact. No aggregation can rescue a failed case. Sustained recovery, installed behavior and time to quality require separate tests.

One fresh worker per scene. Apply the Phase 407 serial lease and competing process checks, inherited lease validation, two consecutive readings ≤15% at least two seconds apart, ≥20% free memory, thermal checks outside the clocks, 6 GiB cache, 13 GiB observed active plus cache, two-million interaction and replay limits and four-second settling. Keep bounded admission, stop on resource failure or instability, preserve unsuccessful receipts and classify contention as incomplete.

## Reproduction

Use the pinned Phase 407 M4 environment from Phases/active. Run each scene separately with fresh paths and separate admission. Set scene=room and phase=411 for the second campaign. Native commands require CPU preflight and lead clearance.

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
export PHASE386_P384_KITCHEN_REPORT="$p/phase384-385-overnight-20261211-085550-kitchen-1.json"
export PHASE386_P384_ROOM_REPORT="$p/phase384-385-overnight-20261211-085550-continue-room-profile-1.json"
scene=kitchen
phase=410
run_id="$(date -u +%Y%m%d-%H%M%S)"
python -B "$d/run_phase410_filter_cost.py" --scene "$scene" --cpu-preflight --out "$p/phase$phase-$scene-cpu-$run_id.json"
python -B "$d/run_phase410_filter_cost.py" --scene "$scene" --attest-m4 --out "$p/phase$phase-$scene-$run_id.json"
```
