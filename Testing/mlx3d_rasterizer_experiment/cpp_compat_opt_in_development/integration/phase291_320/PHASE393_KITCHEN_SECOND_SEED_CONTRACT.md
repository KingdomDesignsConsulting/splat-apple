# Phase 393 Kitchen second-seed compact-loss qualification

Repeat the Phase 392 development-only comparison on authenticated Phase 331 seed 20403. Use the literal directional v4 route (A) and frozen Phase 387/389 compact three-lane loss route (B). This is a second seeded training configuration on the same Kitchen scene. Treat its initializer, sampler and population RNG as a single configuration when interpreting results across seeds.

## Fixed inputs and controls

- Bind the five seed-20403 initialization arrays to the original Phase 331 seed receipt and source hashes. Rebind the same 255 train-view raster order, calibrated camera frame, 640×480 training RGB shards and target index from the verified Phase 341 store. Freeze this seed's sampler order and descriptor explicitly and require both routes to use the same initializer, order, training data, optimizer, population policy and renderer.
- Bind the same 12 Phase 330 development camera identities and Phase 392 development target bytes. Independently check their camera-frame compatibility with seed 20403 before reusing the companion. Keep it separate from the trainer. The 12 Kitchen and 41 Room final roles remain sealed.
- Authenticate Phase 392 as the first-seed reference for this protocol. Use a genuine new-seed v4 control as the equal-step checkpoint oracle. Do not compare absolute training state bytes across seeds.

## Native training, scoring and decision

Run three fresh 600-update pairs in A/B, B/A, A/B order. Observe shared step 0 and every 60 steps. Keep all Phase 392 clock rules, including route setup once, synchronized updates and separate publication and scoring. Require exact initialized parameter arrays, camera exposure, edit traces and all 19 checkpoint tensors and full archive bytes among all six runs at matched steps. Preserve separate training receipts and private archives.

After all six exact runs, authenticate the private development companion and score each shared snapshot once via the existing corrected renderer in a separately admitted worker. Preserve float-RGB PSNR/SSIM arithmetic and the 12-view means. Use the new seed's step-0 baseline plus 3.0103 dB PSNR and SSIM at least its step-0 value. Require the first observed qualifying step to agree across all six runs. Preserve the latest observation at or before the shorter observed endpoint as the common-budget diagnostic. Report both steps and both quality differences. A missing crossing through step 600 is right-censored and the first-passage result stays inconclusive.

The Phase 392 speed limits apply unchanged. The median paired B/A ratio must be at most 0.98, paired ratio spread max/min at most 1.10, and per-arm crossing and full training clock spreads max/min at most 1.15. Keep timing spread separate from exactness. Do not pool incomplete campaigns. Preserve both seeds' decisions and leave release qualification separate. Keep checkpoints, raw logs and targets private.

Use the existing serial M4 lease across Splat-Apple, Triangle Splatting and Flash-iOS. Require two readings at or below 15% at least two seconds apart, at least 20% free memory, four-second settling, 6 GiB MLX cache, 13 GiB live plus cache, and unchanged interaction and replay limits.

[Phase 392 frozen protocol](PHASE392_KITCHEN_TIME_TO_QUALITY_CONTRACT.md) · [Phase 392 closeout](PHASE392_KITCHEN_TIME_TO_QUALITY_RESULTS.md)
