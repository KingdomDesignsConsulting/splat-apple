# Phase 389 · Sustained paired Kitchen and Room training

Start from the Phase 387 three-lane fixed-target loss and the Phase 388 Room cold-recovery result. The previous full-step timing covered four individual training states. This gate compares complete training trajectories under identical fixtures and the existing M4 admission policy. [Candidate qualification](PHASE387_THREE_LANE_LOSS_RESULTS.md) · [Room recovery](PHASE388_COMPACT_LOSS_RESTART_RESULTS.md)

## Matrix and exactness

Compare genuine directional v4 (A) against the frozen three-lane shadow loss (B) through the actual streamed prepared-training entry point. Each arm starts from the authenticated initialization in its own admitted process. Use Kitchen's 600-step Phase 376 run (five population edits, two sampler wraps) and Room's 241-step Phase 380/383 run (two edits). Preserve sampler, seed, descriptor, target set, objective, renderer, and optimizer.

| Pair order | Scene | Steps per worker | Arm order |
| --- | --- | ---: | --- |
| 1 | Kitchen | 600 | A then B |
| 2 | Room | 241 | A then B |
| 3 | Kitchen | 600 | B then A |
| 4 | Room | 241 | B then A |

Require the entire checkpoint, header, all 19 tensor fields, corrected preview descriptor and RGB digest to match retained genuine v4 and each sibling arm. Verify camera exposures and population edit records, plus the captured native directional worklists. Use the same lightweight observation on both arms. The raw evidence must survive any failed gate.

## Timing and admission

Use elapsed time reported by the real training loop, including initialization, target streaming, observation, updates and population edits. The separately recorded worker wall time also includes process setup and corrected-preview publication. The compact filter factory is initialized once separately from the training timer. Its provisioning is recorded separately. The gate uses the two paired candidate/control training-time ratios in each scene. Require a median **≤0.98** in both scenes, max/min paired ratio **≤1.10**, and max/min elapsed time for each individual route **≤1.15** within each scene. A gross-jitter failure makes that scene's speed verdict inconclusive. Two pairs are a bounded qualification screen.

Keep the machine-wide serial GPU lease shared with Triangle Splatting and Flash-iOS. Require two readings at or below 15%, at least two seconds apart, 20% minimum free memory, four-second settling, 6 GiB MLX cache, 13 GiB observed live plus cache, and the unchanged interaction/replay caps. Contention is incomplete evidence. Keep raw logs, images, models and checkpoints on the host.

Advance to the installed opt-in package smoke only after sustained exactness and both performance screens pass.

## Reproduction

From `Phases/active` with the pinned `splat_apple` Python 3.13 environment:

```sh
d=Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration
p="$PWD/results/phase291-320"
export PHASE376_INPUT_ROOT="$p"
export PHASE376_DESCRIPTOR="$p/phase376-directional-full-budget-fixture-20261209-180126/descriptor.json"
export PHASE380_ROOM_FIXTURE="$p/phase380-fresh-directional-room-20261209-181200"
export PHASE384_P383_REPORT="$p/phase383-projection-20261211-081114.json"
export PHASE388_P387_REPORT="$p/phase387-three-lane-20261211-093000.json"
export PHASE389_P376_REPORT="$p/phase376-directional-full-budget-20261209-180332.json"
export PHASE389_P388_REPORT="$p/phase388-loss-restart-20261211-093717-retry.json"
run_id="$(date -u +%Y%m%d-%H%M%S)"
umask 077
python "$d/run_phase389_paired_loss_training.py" --cpu-preflight --out "$p/phase389-cpu-$run_id.json"
python "$d/run_phase389_paired_loss_training.py" --attest-m4 --out "$p/phase389-native-$run_id.json"
```
