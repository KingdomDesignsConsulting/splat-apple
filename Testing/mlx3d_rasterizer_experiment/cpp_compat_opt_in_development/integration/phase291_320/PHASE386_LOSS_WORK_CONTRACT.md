# Phase 386 · Attribute v4 loss work and screen immutable filter reuse

Phase 384 ranked the existing L1/DSSIM loss and image VJP first on all four frozen Kitchen and Room update states. The prior target-moment cache changed dynamic-population trajectories and reduced Bonsai endpoint quality. This experiment tests a different mechanism in an isolated harness. It retains the original five-moment grouped convolutions, their order and the existing objective.

## Jobs

| Serial worker | Training cameras | Starting states |
| --- | --- | --- |
| Kitchen | `train-0049` and `train-0000` | Frozen Phase 383 initialization and exact step-one checkpoint |
| Room | `train-0138` and `train-0168` | Frozen Phase 383 initialization and exact step-one checkpoint |

Authenticate Phase 383 inputs and checkpoint evidence and reopen the Phase 384 profile artifacts. Record detached L1/DSSIM loss plus RGB VJP timing and separate synchronized grouped-convolution and pointwise evidence. Attribute only what the instrumentation observes. Fences affect scheduling, and diagnostic stage timings have no complete-step sum.

Make the exact baseline Gaussian filter tensors once inside the admitted MLX GPU stream. The candidate retakes the existing forward and autodiff routes with identical immutable filters. It adds no target cache, changes no production source, and uses no private development or final images. Report one-time filter preparation separately from warm update cost.

## Gates

1. Verify the candidate’s loss and detached RGB cotangent, plus the actual v4 step’s loss, RGB, five gradients, all 19 checkpoint fields and whole checkpoint bytes. Match the authenticated Phase 383 v4 references. Exactness is a hard gate. Retain diagnostic evidence and any mismatch without treating a failed case as valid cost evidence.
2. In exact cases, measure two warm and at least twelve balanced alternating baseline/candidate pairs. Start from the same state, time the actual training update and explicit synchronization, and exclude state restoration and readback. Keep warm and measured samples separate. Require median paired candidate/v4 **≤0.98 in each of the four cases** for a material screen pass. A pass would support another opt-in test across an edit and cold recovery.
3. Use the existing shared GPU lease with one worker at a time, two readings at or below 15% separated by at least two seconds, a 20% minimum free-memory reading, four-second settling, the 6 GiB cache limit, 13 GiB observed live-plus-cache, and unchanged two-million interaction/replay limits. Busy or inaccessible admission is incomplete evidence. Keep raw artifacts local.

## Reproduction

From `Phases/active`, use the pinned CPython 3.13 `splat_apple` environment.

```sh
d=Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration
p="$PWD/results/phase291-320"
export KITCHEN_PHASE369_PREPARED="$p/phase369-fresh-directional-kitchen-20261209-173744"
export PHASE380_ROOM_FIXTURE="$p/phase380-fresh-directional-room-20261209-181200"
export PHASE384_P383_REPORT="$p/phase383-projection-20261211-081114.json"
export PHASE386_P384_KITCHEN_REPORT="$p/phase384-385-overnight-20261211-085550-kitchen-1.json"
export PHASE386_P384_ROOM_REPORT="$p/phase384-385-overnight-20261211-085550-continue-room-profile-1.json"
run_id="$(date -u +%Y%m%d-%H%M%S)"
umask 077
python "$d/run_phase386_loss_work.py" --cpu-preflight --out "$p/phase386-cpu-$run_id.json"
python "$d/run_phase386_loss_work.py" --attest-m4 --out "$p/phase386-native-$run_id.json"
```

[Two-scene profile and next action](PHASE384_385_OVERNIGHT_RESULTS.md) · [Phase 383 exact update evidence](PHASE383_PROJECTION_QUALIFICATION_RESULTS.md) · [Earlier cache decision](../PHASE262_DYNAMIC_TARGET_CACHE_INTEGRATION.md)
