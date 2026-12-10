# Kitchen capacity extensions on the M4

Both guarded tests passed across four fresh CLI processes. Each resumed endpoint matched uninterrupted training byte for byte across the checkpoint and all 19 tensors. Both tests reproduced every scheduled population edit and the native float32 preview. The public PNG checks passed. The workers used the authenticated prepared training inputs and opened zero source, development or final images.

| Measurement | Phase 346 streamed v2 | Phase 347 prepared v1 |
|---|---:|---:|
| Resolution | 704 × 528 | 336 × 252 |
| Initial and final Gaussian count | 4,096 | 6,144 |
| Uninterrupted / saved prefix / resumed updates | 241 / 239 / 2 | 121 / 119 / 2 |
| Uninterrupted trainer updates/s | 8.758 | 22.085 |
| Uninterrupted / prefix / resumed process wall time (s) | 28.284 / 25.986 / 0.508 | 6.363 / 4.489 / 0.379 |
| Preview process wall time (s) | 0.270 | 0.270 |
| Maximum process RSS (MiB) | 228.11 | 296.11 |
| Preview interactions | 924,462 | 406,109 |
| Preview MLX active / cache (MiB) | 8.36 / 54.62 | 3.40 / 26.28 |
| Preview train-view PSNR (dB) | 15.845 | 15.312 |
| Peak GPU admission | 7% | 7% |

Phase 346 reproduced 54 clones, 74 splits and 128 prunes at step 120, then 53 clones, 75 splits and 128 prunes at step 240. Phase 347 reproduced 62 clones, 66 splits and 128 prunes at step 120. Process timing includes startup and authenticated read/write operations. Trainer updates per second uses the public training-loop clock. PSNR describes only the decoded training-camera preview.

[Experiment contract](PHASE346_347_CAPACITY_EXTENSIONS_CONTRACT.md) · [Aggregate receipts](phase346_347_capacity_extensions_readback.json)
