# Phase 400 · Mixed-scene installed renderer soak results

**Passed on the tested Apple M4.** A single isolated Phase 390 consumer completed 256 complete cycles of the fixed mixed-scene schedule. All 1,024 frames matched the Phase 394 float32 RGB, decoded RGB and interaction count. The first four published PNG files matched Phase 394 byte for byte and retained their decoded RGB hashes. The worker authenticated two unchanged endpoints and four unchanged descriptors. No source photos, packed RGB targets, development or final images were read.

| Order | Scene and camera | Raster | Interactions | Warm p50 | Warm p95 | Final-window p95 |
| ---: | --- | --- | ---: | ---: | ---: | ---: |
| 1 | Kitchen `train-0090` | 640×480 | 647,594 | 9.159 ms | 10.296 ms | 9.790 ms |
| 2 | Room `train-0138` | 384×256 | 147,598 | 4.348 ms | 5.183 ms | 4.798 ms |
| 3 | Kitchen `train-0049` | 1024×768 | 1,628,067 | 19.245 ms | 20.989 ms | 20.624 ms |
| 4 | Room `train-0168` | 960×640 | 218,079 | 5.222 ms | 5.908 ms | 5.845 ms |

Warm timing excludes the first cycle. The synchronized render samples totaled 9.918 seconds. The isolated child took 16.459 seconds wall time, including its import, input authentication, PNG publication and hash/readback overhead. The supervisor held the lease for 58.257 seconds across setup, contention checks, rendering, validation and release. Two busy readings deferred admission. GPU readings at admission were 15% and 11%, and free system memory was 55% before and after the child.

| Cycles | Frame samples | Peak sampled MLX live + cache |
| --- | ---: | ---: |
| 0 | 4 | 193,617,194 bytes |
| 1–63 | 252 | 200,138,026 bytes |
| 64–127 | 256 | 196,222,250 bytes |
| 128–191 | 256 | 200,138,026 bytes |
| 192–255 | 256 | 200,138,026 bytes |

The final warm window matched the first warm window's sampled peaks of 200,138,026 bytes live plus cache and 187,582,181 bytes cache alone. Its p95 was lower for each case. Independent CPU readback verified source and installed origin, the lease lifecycle, full observation schedule, signatures and published PNGs. It recomputed all window peaks and percentile summaries.

| Private evidence | SHA-256 |
| --- | --- |
| CPU preflight | `8d4b8eff1579917fc9604047febf9a2493a41a52992eb75fcb4e91828b6184ce` |
| Native supervisor | `c924aeca24badfe18783d4e2ef7685d6a982172ac15843f539cdb16978e5e2f4` |
| Supervisor log | `8c5791ac49cb38bf1ffcd08e3a05022d78fce25ff4c1c21229f33bcc064082d2` |
| Installed worker | `0522ccf83a1c7a55866a1fe393334b8ce3ef2d2a138d15a4941ece2ea3f8f56c` |
| Raw renderer readings | `9e88593564a62f1813ece7f07f0874d805a21892be9d1de9035dda6260d96243` |

**Decision.** Qualify repeated scene, camera and raster switching in one installed M4 consumer for this exact schedule and observed elapsed time. Higher populations, additional camera boundaries, hours-long stability and other SoCs remain separate qualification work. [Frozen contract](PHASE400_RENDERER_SOAK_CONTRACT.md) · [Phase 394 coverage](PHASE394_RENDERER_COVERAGE_RESULTS.md)
