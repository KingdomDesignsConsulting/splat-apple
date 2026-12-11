# Phase 383 projection reuse cold restart and paired update cost

Compare the pinned Phase 381 test fork with the unmodified directional v4 training session. Phase 382 qualifies two exact Kitchen Adam updates. This gate adds cold recovery, a population edit and measured cost on two scenes. Both paths retain the verified renderer, objective, optimizer, policy and admission safeguards. The projection fork stays experimental.

## Recovery gate

Authenticate the Phase 380 Room prepared training fixture (4,096 initial Gaussians, 384 × 256, 251 training views). Run four fresh CLI children inside individually admitted workers, in this order.

| Worker | Path | Update range |
| --- | --- | --- |
| 0 | v4 control | 0 → 241 |
| 1 | Projection fork, uninterrupted | 0 → 241 |
| 2 | Projection fork, checkpoint prefix | 0 → 237 |
| 3 | Projection fork, cold restore | 237 → 241 |

Use the streamed training entry point, original checkpoint authenticator and corrected preview. The uninterrupted and restored fork endpoints must match the fresh v4 comparison and the authenticated Phase 380 endpoint. Require complete checkpoint bytes, all 19 decoded tensors and headers, corrected preview RGB digest, ordered exposures and edit receipts. Compare exact loss, RGB and all five gradients at steps 238–241 across the control and both fork trajectories. The restored suffix must activate directional pullback at step 238 (Room `train-0134`, three selected rows, three interactions and 7,518 visits), cover ordinary updates at steps 239–241 and include the nonempty edit at step 240. Check the split checkpoint and resume digest before launching the child.

## Full training-step cost gate

After recovery passes, run one individually admitted worker per scene. Each compares fresh, matched v4 and projection-fork sessions for the actual active first update and the ordinary second update from the same authenticated step-one state.

| Scene | Training size | Active camera | Ordinary camera |
| --- | --- | --- | --- |
| Kitchen | 640 × 480 | `train-0049` | `train-0000` |
| Room | 384 × 256 | `train-0138` | `train-0168` |

Use two alternating warm pairs and twelve measured pairs per case, with six control-first and six fork-first pairs. Time the original session update from immediately before the call to completion of explicit MLX evaluation of its observable outputs and optimizer/bookkeeping state. Exclude fixture/session construction, observation, hashing and checkpoint I/O. Require exact loss, RGB, five gradients and checkpoint state with finite outputs in every pair. Retain raw pair times, order, allocator observations and warm results privately.

For each scene separately, the median paired fork/control ratio must be **≤0.98 for the active case and ≤1.02 for the ordinary case**. These are new screening thresholds for these four controlled updates. Report the median and p90 per arm and the raw paired ratios. No pooled score or tuning of thresholds after readback. A cost failure keeps the fork out of integration. A pass supports a broader timed workload and independent review.

All workers require the common advisory lease, two readings at or below **15%** at least two seconds apart, **20%** free system memory, four-second settling, the existing **6 GiB** MLX cache limit, **13 GiB** live-plus-cache observation and unchanged two-million interaction/replay limits. Admission contention is incomplete evidence. Prepared training inputs, original receipts, checkpoints, logs and images stay local.

## Reproduction

Run from the active experiment checkout, using the pinned `splat_apple` CPython 3.13 environment. Set the two inputs to the authenticated preparation directories from Phases 369 and 380.

```sh
d=Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration
p="$PWD/results/phase291-320"
export KITCHEN_PHASE369_PREPARED="$p/phase369-fresh-directional-kitchen-20261209-173744"
export PHASE380_ROOM_FIXTURE="$p/phase380-fresh-directional-room-20261209-181200"
run_id="$(date -u +%Y%m%d-%H%M%S)"
python "$d/run_phase383_projection_qualification.py" --cpu-preflight --out "$p/phase383-preflight-$run_id.json"
python "$d/run_phase383_projection_qualification.py" --attest-m4 --out "$p/phase383-projection-$run_id.json"
```

[Phase 380 Room endpoint](PHASE380_DIRECTIONAL_ROOM_RESTART_RESULTS.md) · [Phase 381 fork](PHASE381_PROJECTION_FORK_RESULTS.md) · [Phase 382 optimizer evidence](PHASE382_FORK_OPTIMIZER_RESULTS.md)
