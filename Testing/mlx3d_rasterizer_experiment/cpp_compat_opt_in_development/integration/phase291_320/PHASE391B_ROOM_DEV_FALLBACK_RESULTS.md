# Phase 391B Room development localization fallback results

The CPU fallback recovered one of three rejected views on the frozen train-only Room map. **The development gate failed at 13 of 15.** Keep Room time-to-quality training and scoring on hold. The original 255-training-view map gate remains `INCOMPLETE_251_OF_255`.

| Development metadata rank | Phase 391 observation | Phase 391B observation | Decision |
| --- | --- | --- | --- |
| 194 | 88/601 inliers (14.64%) | At 72 neighbors with two votes, 78/663 (11.76%), p95 3.7990 px, five cells | All attempts miss the 25% ratio |
| 236 | p95 4.005809 px | At 48 neighbors, 209/810 (25.80%), p95 3.814078 px, 13 cells | Pass on the first fallback attempt |
| 300 | One occupied 4×4 grid cell | One cell in every attempt. At 72 neighbors with two votes, 53/203 (26.11%), p95 2.495582 px | Misses the four-cell requirement |

All 12 previously accepted pose records were preserved. The 13 accepted poses have 2.505384 px median and 3.955172 px worst per-view p95 reprojection error, with at least 209 inliers. All fallback thresholds, calibration, training map and train-only database were held fixed. Eighteen cumulative staging reads covered 15 distinct development images. The fallback read only the three original rejects. All 41 final views remained sealed, zero original training images were restaged, and no GPU worker ran. The legacy helper applied BLAS and OMP environment requests of three threads. Actual library concurrency was unmeasured.

## Map support and next decision

| Development metadata rank | Unique training landmarks at 24 / 48 / 72 neighbors | Landmarks observed by at least two neighbors | Before / after at 72 neighbors |
| --- | --- | --- | --- |
| 194 | 2,325 / 5,117 / 8,261 | 1,717 / 4,150 / 7,663 | 37 / 35 |
| 300 | 2,767 / 6,745 / 11,818 | 2,455 / 6,430 / 11,261 | 68 / 4 |

These counts describe stored training-camera observations and leave query visibility undetermined. Stop widening the temporal neighborhood. Freeze a distinct match-selection experiment for rank 194 and a spatially distributed matching experiment for rank 300, keeping both on the same frozen map initially. Keep the full 15-view admission gate and the 41-view final seal.

The Phase 392 CPU assembler is staged against the Phase 391 and 391B receipt schemas. Its training preflight verified the original 251-view Phase 358 fixture and rederived the fresh v4 identity `a6c6a75b83f56901afaf9e282df91ec3f18f99181edb9ffcab8a5a55d681f858`. The assembler rejected the actual incomplete composite before reading development pixels or creating output. The successful full assembly path awaits a verified 15-view receipt and a schema binding for the eventual recovery experiment.

## Reproducibility

The independent audit verified all eight source and provenance blobs at frozen commit `ef9d80a74cb3a2769b789a65c1aa3b5defcb6b02`, the accepted parent records, the deterministic attempt order and the attempt decisions. The native fallback exited with code 1 for the unmet gate. Private receipts and logs are retained on the host.

| Evidence | SHA-256 |
| --- | --- |
| Phase 391 native receipt | `5d56d57292685daedb2ac932b93f8570f8dded8299affa9d3ab8b63106c67973` |
| Phase 391 native log | `0c4107b6c432c38fca294711623d43419983295ec43428fff643bdf652283969` |
| Phase 391B composite receipt | `8b8d2aebb877a5687664872cac189d3a1b3c8f95c72e682b7f3bc638732fc930` |
| Phase 391B native log | `f7a05057bc24440e127b1eccd2b59db34315d80ae5cfbd88389e3848e1a87bc4` |

[Phase 391 readback](PHASE391_ROOM_251_DEV_LOCALIZATION_RESULTS.md) · [Frozen fallback contract](PHASE391B_ROOM_DEV_FALLBACK_CONTRACT.md) · [Guarded Phase 392 assembler](../prepare_phase392_room_dev_quality.py)
