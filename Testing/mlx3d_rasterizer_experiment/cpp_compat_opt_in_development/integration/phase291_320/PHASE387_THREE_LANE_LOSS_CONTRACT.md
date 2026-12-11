# Phase 387 · Restrict convolution input gradients to RGB-dependent moments

Phase 386 found that each grouped convolution forward and input VJP cost about 7.5 ms on Kitchen and 2.6 ms on Room in separately fenced measurements. Filter materialization alone passed bitwise parity and missed the full-step cost threshold in all four states. This experiment moves to the convolution backward workload. [Phase 386 readback](PHASE386_LOSS_WORK_RESULTS.md)

## Candidate and scope

Keep the original five-lane grouped-convolution forward and unchanged L1/DSSIM arithmetic. The rendered RGB affects the image, image-square and image–target product lanes (indices 0, 2 and 4). The custom input VJP gathers those three lanes and applies the equivalent vertical then horizontal input pullback with the original weight tensors. The original RGB moment-pack pullback receives the active gradients in their canonical positions and zero gradients in the two frozen target-only positions. This callable qualifies RGB differentiation with an immutable target. It does not provide a target-gradient API.

The isolated candidate materializes its immutable Gaussian filters once, as in the Phase 386 candidate. Setup time and payload are recorded separately so the prior failed filter-only screen remains distinguishable. No production dispatch imports this candidate.

## Gates

- Authenticate the Phase 383 and 386 evidence and the same Kitchen and Room active/ordinary camera states. Require bytes to match for the active slices of both convolution input VJPs, detached loss and RGB cotangent, actual training loss and RGB, all five gradients, Adam/lineage state, all 19 decoded checkpoint fields and the entire checkpoint envelope. Keep mismatching evidence private. Skip paired timing when training output parity fails. A failed intermediate witness blocks qualification even if the output-level equality screen completes.
- If exact, take two warm pairs and at least twelve alternating, matched-state full-step pairs per case. Time actual training through explicit device synchronization. Require median paired candidate/v4 **≤0.98 in each of the four cases**. A qualifying result supports longer validation across a population edit and cold recovery.
- Admit native workers serially under the existing shared M4 lease. Require two samples at or below 15%, at least two seconds apart, 20% minimum free memory, four-second settling, 6 GiB MLX cache, 13 GiB observed live-plus-cache, and unchanged two-million interaction/replay caps. Respect Triangle Splatting and Flash-iOS usage. Keep raw targets, checkpoints and logs private.

## Reproduction

In `Phases/active`, run with the pinned `splat_apple` Python 3.13 environment:

```sh
d=Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration
p="$PWD/results/phase291-320"
export KITCHEN_PHASE369_PREPARED="$p/phase369-fresh-directional-kitchen-20261209-173744"
export PHASE380_ROOM_FIXTURE="$p/phase380-fresh-directional-room-20261209-181200"
export PHASE384_P383_REPORT="$p/phase383-projection-20261211-081114.json"
export PHASE386_P384_KITCHEN_REPORT="$p/phase384-385-overnight-20261211-085550-kitchen-1.json"
export PHASE386_P384_ROOM_REPORT="$p/phase384-385-overnight-20261211-085550-continue-room-profile-1.json"
export PHASE387_P386_REPORT="$p/phase386-loss-work-20261211-091630.json"
run_id="$(date -u +%Y%m%d-%H%M%S)"
umask 077
python "$d/run_phase387_loss_work.py" --cpu-preflight --out "$p/phase387-cpu-$run_id.json"
python "$d/run_phase387_loss_work.py" --attest-m4 --out "$p/phase387-native-$run_id.json"
```
