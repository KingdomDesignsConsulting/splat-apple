# Phase 399 · Kitchen deterministic raster backward attribution

**The deterministic tile partials kernel led both Kitchen states.** The two authentic compact-loss checkpoints matched byte for byte after the instrumented and uninstrumented updates. This result routes the next Kitchen investigation to the tile kernel. It measures attribution on the captured states and establishes no speed improvement.

| Measurement | Active Kitchen median / p90 | Ordinary Kitchen median / p90 |
| --- | ---: | ---: |
| Complete step, no substage hooks | 74.256 / 76.991 ms | 76.094 / 77.471 ms |
| Enclosing backward call with substage hooks | 32.350 / 33.304 ms | 36.432 / 37.260 ms |
| Shape factors kernel | 0.209 / 0.217 ms | 0.200 / 0.212 ms |
| Tile partials kernel | 26.377 / 26.703 ms | 29.962 / 30.521 ms |
| Sort of materialized packed keys | 2.360 / 2.599 ms | 2.819 / 3.101 ms |
| Fixed-order row reduction kernel | 1.777 / 1.978 ms | 1.992 / 2.015 ms |

Both tile-kernel medians met the preregistered routing criteria. They were 11.18× and 10.63× their respective runner-up medians. Neither state entered the clamped covariance fallback. The enclosing diagnostic includes the substage fences. The subspans are non-additive, exclude input preparation and key construction, and cannot be used to predict a full-step speedup.

The single Kitchen worker retained two warm repeats, 12 complete-step samples and five fenced diagnostic samples per state. Independent verification checked 78 source identities, raw timing distributions, actual and detached image cotangents, output signatures, 19 decoded checkpoint tensors and byte-identical post-update states. The two GPU admission samples were 13% and 13%, free system memory at launch was 55%, and peak sampled active plus cached MLX memory was 656,121,328 bytes. The worker read the two prepared training targets and zero raw, development or final views. The supervisor closed its lease after the result.

## Decision

Try an isolated tile kernel change only with a measured opportunity. An exact candidate can test skipping the subgroup reduction on interactions where every contributing lane would otherwise enter the accumulation with those same zero values. Preserve ordered interactions and validate the entire per-interaction partial array before paired full-step timing. Leave row-reducer work lower priority on these captured states. Room retains the separate Phase 398 loss-led result.

| Private evidence | SHA-256 |
| --- | --- |
| Native supervisor | `9af9ad9b0c98106454a9605ac3ce6e1c210535ce8214d910e815cc4c8ffb3720` |
| Kitchen worker | `6d01debdf3798e98ff5c0bcd5fd4f6e2b917a7b2de5836583ab33c2b226d8a0c` |
| Independent readback | `aa33f1723dc433ac7348b0f3ffd6789a4f7938cff340c9542a0258ef7fa1ad99` |

[Contract](PHASE399_RASTER_BACKWARD_PROFILE_CONTRACT.md) · [Compact-loss profile](PHASE398_COMPACT_LOSS_PROFILE_RESULTS.md)
