# Phase 392 Kitchen compact-loss time-to-quality results

**The frozen Kitchen development gate passed.** Both routes first met the target at observed step 240 on all three pairs. Compact loss had a median paired first-observed time ratio of **0.936678**, a **6.33%** reduction in synchronized training time at the same measured quality. This is evidence on the fixed 640×480 Kitchen fixture and seed 20402.

| Pair | Order | v4 at step 240 | Compact loss at step 240 | Compact / v4 |
| --- | --- | ---: | ---: | ---: |
| 1 | A/B | 26.350 s | 23.586 s | 0.895099 |
| 2 | B/A | 23.997 s | 22.478 s | 0.936678 |
| 3 | A/B | 23.082 s | 22.110 s | 0.957901 |

Initial mean quality on the 12 authenticated development views was 12.862348 dB PSNR and 0.312521 SSIM. The frozen crossing required 15.872648 dB and at least 0.312521 SSIM. Step 180 remained below the PSNR threshold at 15.697648 dB. Step 240 scored 16.024779 dB and 0.347268 SSIM. The discrete observation grid bounds the recorded crossing. Paired ratio spread was 1.070163 (limit 1.10). Per-route crossing spreads were 1.141587 for v4 and 1.066741 for compact loss. Per-route full-clock spreads were 1.096047 and 1.048698. All meet 1.15, with the v4 crossing spread close to the ceiling.

## Common-budget diagnostic

| Pair | Common observed budget | v4 state | Compact-loss state | Compact minus v4 PSNR / SSIM |
| --- | ---: | ---: | ---: | ---: |
| 1 | 57.038 s | 540 | 600 | −0.150812 dB / −0.012332 |
| 2 | 55.469 s | 540 | 600 | −0.150812 dB / −0.012332 |
| 3 | 54.390 s | 540 | 600 | −0.150812 dB / −0.012332 |

The shared trajectory scored 17.738115 dB and 0.382832 SSIM at step 540, then 17.587302 dB and 0.370500 at step 600. The faster arm exposed the later, lower-scoring snapshot at each common budget. Equal-step quality and full checkpoint state agree across routes. Preserve this result alongside the positive crossing result.

## Exactness and resource readback

The fresh retry completed 3,600 updates across six workers, with no worker reuse. Its 60 positive checkpoints were byte-identical across arms at every sampled step, covering 1,140 decoded tensor fields. The six initial states matched, and each step-600 endpoint was byte-identical to authentic Phase 376. Camera exposures, five population edits per arm and directional work traces matched. The independent audit also checked 84 source hashes, admission receipts, and lease release.

| Pair | Order | Full v4 clock | Full compact clock |
| --- | --- | ---: | ---: |
| 1 | A/B | 62.386 s | 57.038 s |
| 2 | B/A | 57.719 s | 55.469 s |
| 3 | A/B | 56.919 s | 54.390 s |

Training clocks include route setup, initialization, target streaming and synchronized updates. Snapshot publication and verification excluded 0.102–0.122 s per arm. Initial observation time was 1.1625 s for the first v4 arm and 0.0174–0.0202 s for the other arms. Retain this spread in the measured times. Admission peaked at 14%, minimum sampled free memory was 47%, and the largest sampled live plus cache was 6,451,636,885 bytes. One 22% reading deferred launch. No development or final images were read by the trainer.

The scorer acquired a separate lease after training exited. A 21% reading deferred it, then 12% and 11% permitted admission. It scored 11 unique states at 12 cameras each, read exactly 12 prepared development targets, and read zero training or final pixels. Independent readback verified 44 scoring sources and all 132 records and rederived the metric aggregates, timing decision and common-budget selection. Scoring peaked at 4,552,843,146 bytes of active plus cached MLX memory and 1,186,921 interactions. Its minimum sampled free memory was 49%. All final views stayed sealed.

| Evidence | SHA-256 |
| --- | --- |
| Complete native training supervisor | `a5d20273063947347bd107387c3c2b3ab65acba985893eadea26aeb5abab7ea1` |
| Complete native training log | `331198c882e33b53666215ebb0318495e5a395ac5edad10256f29b69588801e6` |
| Scorer CPU preflight | `840ce4127b8f4aaf70b699aefed95322431b32324874f61a8bb0f6cc1a9cb9ae` |
| Native scorer supervisor | `df1203456b52d42b4a37f0c28b3cce9c8a7595a940f89e77426887c1a859dc01` |
| Native per-view score journal | `2561e9477c9ef075ae60d2219463036c30d3b7a6a242e6310c54fe3431d673b3` |

## Decision

Keep compact loss opt-in and experimental. The fixed Kitchen fixture meets the first-observed time-to-quality gate. The next qualification should repeat the exact paired comparison on a second frozen Kitchen initialization and retain the common-budget diagnostic to distinguish timing gains from stopping-point variation. Keep Room development evaluation blocked on its 15-view pose gate and preserve the prior renderer candidate decisions.

[Protocol](PHASE392_KITCHEN_TIME_TO_QUALITY_CONTRACT.md) · [Development companion](PHASE392_KITCHEN_DEV_COMPANION_RESULTS.md) · [Attempt 1 and reproduction](PHASE392_KITCHEN_TIME_TO_QUALITY_ATTEMPT_1.md)
