# Splat-Apple practical training engineering report

The independent `experiment/m4-phase231-practical-training` campaign is **qualified for bounded opt-in M4 research**. Phase 231 verified the triangle Bonsai study separately from the Gaussian replay and reconstructed its reference checkpoint byte-for-byte. The experimental v2 checkpoint and MLX CPU population transactions passed separately.

Frozen baseline evidence is `543c2c1698e558f93693e7033cae28abcce5ee32`. The exact Phase 230 source is `2aed0f9d5977ec06f3000fa606b9ffd6970b0906`. The matching Phase 200 native control is `a1ad058ba912056b1f15414ac1243494d71dd356`.

| Phase | Admitted workers | Highest admitted percent | Lowest free memory percent |
| --- | --- | --- | --- |
| 232 | 6 | 21 | 74 |
| 233 | 8 | 26 | 74 |
| 234 | 4 | 20 | 74 |
| 236 | 5 | 19 | 74 |
| 237 | 4 | 27 | 74 |
| 256 | 2 | 16 | 74 |
| 257 | 4 | 23 | 74 |
| 258 | 2 | 22 | 74 |
| 259 | 1 | 23 | 74 |

The 37-view Bonsai reference measures interpolation within one acquisition. The frozen training-only map, camera identities, source image hashes, sampler trace and recovered checkpoint are documented separately. No matched production evaluation was found in the verified records.

Read [architecture routing](PHASE235_ADAPTIVE_ARCHITECTURE_DECISION.md), [matched quality](PHASE257_REAL_SCENE_QUALITY_AND_TIME_TO_QUALITY.md), [sustained recovery](PHASE258_DYNAMIC_TRAINING_STABILITY_AND_RECOVERY.md), and [final release disposition](PHASE260_FINAL_PRACTICAL_TRAINING_QUALIFICATION.md).

At equal steps the dynamic held-out PSNR changes were Fern +0.360 dB, Bonsai +0.251 dB. See the matched common-time and threshold comparison before selecting a population policy.

The separate target cache reduced elapsed time by Fern 14.0%, Bonsai 10.5% on matched 600-step fixed-population runs. Its real-scene peak allocation increased by roughly 8 MiB. The dynamic trial and private wheel keep the frozen Phase 230 objective. [Loss and gradient contract](PHASE236_CACHED_TARGET_DSSIM_MOMENTS.md) · [Real-scene cache comparison](PHASE237_REAL_SCENE_TARGET_CACHE.md)

The installed wheel uses the practical trainer and v2 checkpoint sources first committed at `4012b42e9bd541912d6ee9121d61cfae355e563e`. Qualification used Apple M4 arm64, macOS 26.7.3, Python 3.13.15, MLX and MLX-Metal 0.32.4, NumPy 2.4.2, Pillow 13.0.0, tqdm 4.70.1, and verified MLX3D 0.3.0 in the disposable worker environment. [Integrated source](PHASE256_INTEGRATED_PRACTICAL_TRAINING_CANDIDATE.md) · [Package identity](PHASE259_TRAINING_PACKAGE_AND_DEPLOYMENT.md)

[Evaluation identities](PHASE231_EVALUATION_PROVENANCE_AND_RECOVERY.md) · [Checkpoint prototype](PHASE238_SCALABLE_POPULATION_CHECKPOINT.md) · [Reproduction](PRACTICAL_TRAINING_QUALIFICATION_GUIDE.md) · [Draft PR #1](https://github.com/KingdomDesignsConsulting/splat-apple/pull/1)
