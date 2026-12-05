# Phase 230 final adaptive training qualification

Disposition is qualified for opt-in fixed-population SH0 research on the tested M4, with measured scale and recovery limits. The core was frozen at `2aed0f9d5977ec06f3000fa606b9ffd6970b0906`. The previously qualified compatibility renderer and Phase 155 forward experiment retain their separate roles. Further hardware qualification and release promotion are deferred. Draft PR #1 remains open for discussion.

## Mathematics

| Parameter | Bounded-planner maximum gradient delta | Installed candidate maximum gradient delta |
| --- | --- | --- |
| means | 5.066e-07 | 1.118e-08 |
| scales | 1.043e-07 | 1.630e-09 |
| quaternions | 4.470e-08 | 0.000e+00 |
| opacities | 3.353e-08 | 8.586e-10 |
| sh_coeffs | 8.568e-08 | 3.874e-10 |

The DSSIM objective and image VJP compared directly with frozen MLX in Phase 206. Maximum deltas were 2.98e−8 and 1.49e−8. Phase 207 compared bitwise RGB, tile IDs and offsets. The Metal forward/VJP source is shared. The prior independent Phase 196 maximum absolute errors were 4.973e−8 for projected means, 6.509e−9 for inverse covariance, 2.084e−8 for opacity, 8.086e−8 for RGB, and 1.329e−7 for compositor background. Phase 197 float64 finite-difference maxima were 1.199e−7 in 3D position, 1.093e−8 in log-scales, 2.313e−8 in quaternions, 9.349e−9 in opacity logits, and 2.155e−8 in SH0. Training uses constant black background and fixed cameras. View-dependent appearance gradients and higher SH degrees are outside the candidate.

## Functionality

| Objective | Disposition |
|---|---|
| Fixed-population SH0 and multiple views in sequence | Qualified on the measured scope |
| Actual-overlap population budgeting | Qualified through 50,000 points at 512×512 for ten steps. A two-million allocation cap is enforced before expansion |
| Checkpoint and same-camera continuation | Four exact tensor round trips and four numerical next-step comparisons, limited to 1–8,192 points by the schema |
| Clone selection and Adam remapping | Independent bounded growth research. Survivors exact and new moments zero |
| Dynamic integration, splitting and pruning | Deferred. Compaction was exercised on CPU only |
| Higher SH, mixed precision and batched views | Deferred |
| Private experimental wheel | Qualified for local installation and smoke testing on the same host |
| Production/default change and broader hardware | Deferred |

## Throughput and quality

Phase 226 measures exact source integration and largest synthetic scale. Phase 225 supplies reversed-order repeats, first-step and warmed timings, forward, objective VJP and Adam probes. Phase 227 supplies separate scene results with independent held-out quality, fixed-step and time-to-quality comparisons. Phase 228 supplies sustained throughput, memory, RSS, cache, checkpoint overhead and recovery. None of the measured workloads represents a full-resolution reconstruction.

[Projected reference](PHASE196_PROJECTED_PARAMETER_GRADIENTS.md) · [3D reference](PHASE197_3D_GAUSSIAN_PARAMETER_GRADIENTS.md) · [Timings](PHASE225_INTEGRATED_TRAINING_REPEAT_AND_STAGE_COSTS.md) · [Quality](PHASE227_REAL_SCENE_TRAINING_AND_TIME_TO_QUALITY.md) · [Recovery](PHASE228_EXTENDED_TRAINING_STABILITY_AND_RECOVERY.md)
