# Phase 291–320 adaptive reconstruction engineering report

## Selection

Retain the bounded Phase 260 practical SH0 trainer at `4012b42e9bd541912d6ee9121d61cfae355e563e`, the Phase 230 objective at `2aed0f9d5977ec06f3000fa606b9ffd6970b0906` and the original population policy. The selected Bonsai experiment uses filename-order training and the three original Phase 295 checkpoints. Phase 155 at `c9e7c1aaa024260b423a4203ffbaf91d90d3294d` remains the separately qualified experimental forward renderer.

## Decisions and evidence

| Phase | Decision |
|---|---|
| 291–294 | Verified protected sources and recovery artifacts, froze the within-acquisition Bonsai protocol and training-only sparse map, and corrected the resized camera convention before baseline training. See the [campaign ledger](phase291_320/EXPERIMENT_LEDGER.md). |
| 295 | Three 600-step SH0 workers each passed a one-step live/restore comparison. All used 4,096 starting Gaussians, 255 training cameras, 256×192 targets, 15 development cameras and a 120-step edit interval. The training-only map contains 132,065 points from 937,260 observations. [Physical baseline](phase291_320/phase295_review/REVIEW.md) |
| 296 | Constrained camera shuffle improved step-600 development PSNR for every seed. Median endpoint gain was 1.471 dB and median equal-time gain was 1.739 dB. The elapsed ratio was 1.032. All six workers reached step 600, and five passed continuation. The sixth exceeded tolerance, so the schedule remains experimental. Cross-run variation in the three sorted baselines also limits the precision of this comparison. [Trajectory audit](phase291_320/phase296_trajectory_audit.json) |
| 297 | Tested two original failing checkpoints. Two fresh restores rendered identical RGB in all eight pairs. Four of four Phase 296 pairs exceeded the scale tolerance and three of four Phase 287 pairs exceeded the quaternion tolerance. This reproduces variability with both copies deserialized from identical bytes. The largest observed differences were 0.004796267 and 0.000024304, respectively. [Original states, commands and scope](phase291_320/PHASE297_ORIGINAL_CHECKPOINT_REPLAY.md) |
| 298 | Two separate CPU implementations agreed on all 14 shape-gradient components in the two captured rows within 1.47e-18. Both rows were newly split children with zero Adam moments and poorly conditioned projected covariances. Small differences in the computed gradients account for the observed Adam updates. The isolated mathematical reference supplies an oracle for the narrow Metal pilot. [Reference](phase291_320/PHASE298_PIXEL_SHAPE_REFERENCE.md) |
| 300–315 | Gave recovery attribution priority over further reconstruction tuning. Deferred alternative initializers, larger real-scene workloads, appearance changes and native speed optimization. No additional training matrices are counted for these slots. |
| 316 | Independently verified all 13 original trainer files and three protected forward hashes. Nine distinct CPU regression cases passed. Two MLX session tests were unavailable during CPU-only execution. Earlier rollback and forward evidence retain their original scope. [Baseline freeze](phase291_320/PHASE316_FROZEN_BASELINE_REVIEW.md) |
| 319 | Real-scene training evidence covers this 4,096-start workload. Earlier 50K synthetic training and portable 50K storage results have separate envelopes. Trained-model import, full-resolution quality, on-device app behavior and integrated native backward deployment remain open. [Scope review](phase291_320/PHASE319_SCOPE_REVIEW.md) |

The baseline reached 14 dB on development at 9.463, 4.767 and 6.506 seconds respectively. No baseline reached 16 dB at a sampled development evaluation. Training timings exclude preparation and initial evaluation and include previous periodic evaluations. The crossing times are upper bounds. Peak sampled Phase 295 interactions were 135,712, peak live-plus-cache allocation was 320.10 MiB, and minimum observed free system memory was 68%.

## Independent execution and custody

The architect selected experiments, serialized the GPU queue, reviewed interactions and integrated the findings. Specialists implemented and operated the physical jobs; other specialists verified source identities, checkpoint digests, numerical references and aggregated metrics. Host-access requests for specialist jobs were relayed through the coordinator because the worker approval prompt was not visible to the owner. The actual supervisors retained the lock, admission, cache, memory and interaction limits.

Private checkpoints, images, captures and full host receipts remain under the recorded local results roots. GitHub holds the approved source, aggregate evidence, checksums and reproduction instructions. Original failures and harness attempts are retained alongside valid results. The [task board](phase291_320/TASK_BOARD.md) and [decision ledger](phase291_320/ADAPTIVE_TRAINING_DECISION_LEDGER.json) record assignment and routing. PRs #1 and #6 remain outside this campaign's integration scope.

## Phase 299 Metal pilot

A first attempt stopped before comparison because the MLX projection helper received NumPy scalar intrinsics. The operator retained its log and repeated the experiment with the pinned Python scalar convention. Both corrected workers passed. For each original Gaussian, four repeated dispatches using a loss cotangent and an independently seeded signed cotangent agreed bitwise within each case. The direct Metal shape derivative agreed with the independent 64-digit reference on all 28 component comparisons and passed all 14 loss-driven Adam parameter checks. The comparator that fixed conic accumulation order and retained the ordinary projection adjoint failed nine of 28 gradient checks. This supports a direct shape derivative as a candidate for implementation. It covers two problematic rows with CPU-prepared geometric factors. It does not repair the full training backward pass. [Independent native evidence](phase291_320/phase299_independent_native.json) · [Retained initial attempt](phase291_320/phase299_initial_attempt.json)

## Phases 317–320: final qualification

The selected three step-600 checkpoints and scoring rules were frozen on GitHub at `49705d4` before any final pixel was read. All 22 final views were scored once for every seed. The independent reviewer verified 66 results against 201 durable reservation and progress events using receipts alone. Median seed-mean PSNR was **13.859154 dB** and median SSIM was **0.367647** at 256×192. All three seeds scored lowest on DSCF5789.JPG (7.65–7.92 dB). These are held-out views localized against a fixed training map from the same Bonsai acquisition. [Final per-view readback](phase291_320/phase317_final_readback.json)

| Seed | Mean final PSNR | Mean final SSIM | Steps 601–605 from two restores |
|---:|---:|---:|---|
| 20402 | 13.679785 | 0.358934 | Passed state tolerances |
| 20403 | 13.859154 | 0.367647 | Passed state tolerances |
| 20404 | 13.927983 | 0.373953 | First violation at 604 in quaternion and opacity |

All seeds had exact next RGB at step 601, and all had some non-bitwise RGB thereafter. The five-step numerical claim failed on the selected filename-order baseline. Peak admitted GPU utilization for the corrected shape pilot, final scoring and continuation stages was respectively 25%, 26% and 27%. Minimum sampled free system memory across those stages was 65%. [Independent continuation audit](phase291_320/phase318_recovery_readback.json) · [Physical commands and receipt locations](phase291_320/PHYSICAL_RUN_COMMANDS.md)

Across Phases 291–320, 20 physical worker attempts ran: 3 baseline training, 6 camera-order training, 2 original-checkpoint replays, 3 shape probes including the comparator setup failure, 3 final-view evaluations, and 3 five-step recovery tests. Zero resumed receipts. Eighteen attempts produced complete worker receipts. One training attempt and the first shape-probe attempt stopped before their complete worker receipts. A complete diagnostic receipt can report a failed numerical contract. Historical Phase 287 runs and CPU tests are tracked separately.

### Successor priorities at the Phase 320 stop

1. Implement the direct shape derivative as an opt-in full-population backward path. Measure per-tile partial buffers and deterministic per-Gaussian reduction under the existing 2M-interaction and 13 GiB observational ceilings. Seven float32 partials per tile–Gaussian interaction use about 53.4 MiB at the cap before indexing and other buffers. Include native factor generation, signed cotangents, empty tiles, overlap and near-plane stress.
2. Replay both original one-step failures and the selected seed-20404 five-step case. Track means, shapes, opacity, appearance and optimizer moments. Then test longer continuations crossing a population edit. Preserve all original failed fixtures and compare live/restored as well as restored/restored states. Measure full-step wall time and peak memory before recommending integration.
3. Reopen the matched camera-order comparison only after a new source passes recovery. Use fresh paired training, equal-time measurements and a separately frozen evaluation cohort for future model selection. The scored final cohort now characterizes the Phase 295 baseline. Larger real-scene training, deployment and alternative appearance remain deferred.

**Decision:** retain the original trainer and filename-order control for bounded research. The Metal result qualifies a two-row derivative pilot. General reproducible continuation, integrated reconstruction improvement and production deployment remain unqualified. Phase 320 closes the assigned campaign.
