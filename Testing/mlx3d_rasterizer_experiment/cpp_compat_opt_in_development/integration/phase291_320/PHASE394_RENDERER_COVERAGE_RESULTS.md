# Phase 394 · Repeated installed corrected renderer coverage

**Passed on the tested Apple M4.** Four fresh admitted workers produced eight corrected source frames and 264 installed frames across eight camera and raster cases. The installed Phase 390 wheel matched the corresponding source preview in float32 RGB, decoded RGB and interaction counts, and the first published PNG matched byte for byte for every case. Each installed run repeated its four cases 32 times after their first observations. The two native-raster anchor cases also matched the historical Phase 376 and Phase 390/380 previews.

| Scene | Camera | Raster | Interactions | Installed warm p50 | Installed warm p95 |
| --- | --- | --- | ---: | ---: | ---: |
| Kitchen | `train-0090` | 640×480 | 647,594 | 9.142 ms | 9.860 ms |
| Kitchen | `train-0090` | 1024×768 | 1,575,969 | 18.948 ms | 20.349 ms |
| Kitchen | `train-0049` | 640×480 | 669,247 | 9.287 ms | 9.994 ms |
| Kitchen | `train-0049` | 1024×768 | 1,628,067 | 19.317 ms | 19.970 ms |
| Room | `train-0138` | 384×256 | 147,598 | 4.420 ms | 5.248 ms |
| Room | `train-0138` | 960×640 | 313,194 | 6.089 ms | 6.717 ms |
| Room | `train-0168` | 384×256 | 122,656 | 4.065 ms | 4.360 ms |
| Room | `train-0168` | 960×640 | 218,079 | 5.031 ms | 5.477 ms |

Timing covers synchronized rendering and excludes PNG publication and audit hashing. Maximum sampled live-plus-cache memory was 311,707,870 bytes. GPU admission was 13%/13%, 14%/13%, 12%/13% and 13%/13%, with 54% free memory at every admission and post-run check. One busy reading deferred work before admission. The existing single-worker lease closed after 69.346 seconds. No source photos, packed RGB targets, development images or final images were read.

Independent CPU readback checked 101 source hashes and all 272 float and decoded observations, including 256 warm repeats. It reopened the 16 private PNGs, authenticated the installed origin against the Phase 390 wheel, and recomputed all eight timing rows. The two historical anchors establish continuity with previous qualification. The six new cases compare source and installed execution of the existing corrected renderer. Their enlarged cameras reproject fixed endpoints and retain the field of view. The installed check does not establish image quality or training at the enlarged resolutions.

| Private evidence | SHA-256 |
| --- | --- |
| CPU preflight | `fb498753c8ee520877ae586adb8bb1eb02f4cc6097cd92525781a1e84b9979a4` |
| Native supervisor | `c18901a7fe088556e20cfcfc73d4d66533cd6acfaa4480c57769e54adcee5739` |
| Supervisor log | `eaa2245fe325a8011155da9a3d03bff2468aac79f8cf552a4666753fbd8b4597` |
| Kitchen source worker | `a0c275ab68b72cbde3a36c558f536f9b6cb269f63718d9b26660d675bacaed49` |
| Kitchen installed worker | `5d51fd03b0f5f49185b85fb28396ee2edef7bb20b3dd71a6b30402a0a07d1cbd` |
| Room source worker | `d948310cbb8d2468d8b3611be1e63b9b572cb7d3b732404b242eac654e14c4ad` |
| Room installed worker | `4cf41ddf0ac4288f65e0d29c7caf5db7fb7f8384ccec49ece2f1969f5da7a774` |

**Decision.** Qualify the existing installed corrected renderer for this bounded two-scene, two-camera, two-resolution-per-scene M4 workload. Next broaden stress across higher populations or longer continuous runs and repeat the frozen workflow on a second Apple Silicon configuration. Maintain the renderer compaction disposition and keep Room development quality separate. [Frozen contract](PHASE394_RENDERER_COVERAGE_CONTRACT.md) · [Installed starting point](PHASE390_INSTALLED_COMPACT_LOSS_RESULTS.md)
