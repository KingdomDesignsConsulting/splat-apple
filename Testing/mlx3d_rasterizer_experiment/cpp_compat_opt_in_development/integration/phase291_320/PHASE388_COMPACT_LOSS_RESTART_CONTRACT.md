# Phase 388 · Sustained Room training and cold recovery with the compact loss VJP

The frozen Phase 387 candidate passed the four-state exactness and paired full-step cost gates. Test it on the original authenticated Room training trajectory before advancing it toward an opt-in runtime. Preserve v4 renderer, optimizer, sampler, budget and publication code. Change the loss only through the frozen experimental callable. [Phase 387 qualification](PHASE387_THREE_LANE_LOSS_RESULTS.md)

## Worker order and coverage

Run three independent M4 processes with the same prepared Room descriptor, 251-view sampler order and seed.

| Worker | Candidate segment | Comparison |
| --- | --- | --- |
| 0 | 0 → 241, uninterrupted | Retained genuine v4 endpoint, full sampler/exposure and edit evidence |
| 1 | 0 → 117, checkpoint prefix | Save the private input for a later isolated process |
| 2 | 117 → 241, authenticated cold resume | Candidate uninterrupted and retained v4 endpoints |

The cold process must cross the nonempty edits at steps 120 and 240. The frozen v4 control records 83 clones, 45 splits and 128 prunes at step 120, then 87 clones, 41 splits and 128 prunes at step 240. Require the original sampler exposures, active directional worklist trace and bounded replay. Step 121 exercises active view slot 202 with eight rows, eight interactions and 16,040 replay visits. Step 238 exercises slot 134 with three rows, three interactions and 7,518 visits.

## Exactness and scope

- Require complete endpoint checkpoint bytes, headers and all 19 fields, corrected preview descriptor bytes and internal float32 RGB digest to agree across both candidate trajectories and the genuine v4 control. Reopen the cold input and output with the checkpoint codec.
- Compare sibling candidate loss, RGB and all five gradients at steps 118–121 and 237–241. The retained v4 per-step signature evidence covers 238–241. Require exact matches there. Verify that the uninterrupted and split candidate traces concatenate to the authentic v4 sampler, edit and directional worklist evidence.
- Require the existing shared M4 lease, two samples at or below 15% at least two seconds apart, at least 20% free memory, 6 GiB MLX cache, 13 GiB observed live plus cache, and the existing interaction/replay bounds and four-second settling. Preserve private evidence and report interrupted admission separately.

This qualifies one 241-step training trajectory and one 124-step cold continuation. Run elapsed times are provenance because the worker is instrumented and the physical starts are unpaired. The Phase 387 paired cost screen remains the relevant measured performance claim.

## Reproduction

From the existing active checkout with the pinned Python 3.13 environment:

```sh
d=Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration
p="$PWD/results/phase291-320"
export PHASE380_ROOM_FIXTURE="$p/phase380-fresh-directional-room-20261209-181200"
export PHASE384_P383_REPORT="$p/phase383-projection-20261211-081114.json"
export PHASE388_P387_REPORT="$p/phase387-three-lane-20261211-093000.json"
run_id="$(date -u +%Y%m%d-%H%M%S)"
umask 077
python "$d/run_phase388_loss_restart.py" --cpu-preflight --out "$p/phase388-cpu-$run_id.json"
python "$d/run_phase388_loss_restart.py" --attest-m4 --out "$p/phase388-native-$run_id.json"
```

[Phase 383 Room control](PHASE383_PROJECTION_QUALIFICATION_RESULTS.md) · [Phase 380 retained Room evidence](PHASE380_DIRECTIONAL_ROOM_RESTART_RESULTS.md)
