# Phase 401 Kitchen subgroup reduction elision

**Passed both frozen Kitchen states.** Only dead SIMD groups skip the reduction. Original rows, both barriers and final stable order are preserved.

| State | Dead groups | Baseline / candidate step | Paired median B/A | Paired p90 |
| --- | ---: | ---: | ---: | ---: |
| Directional | 4,161,131 / 5,350,376 (77.77%) | 74.146 / 66.424 ms | 0.893533 | 0.901580 |
| Ordinary | 5,054,682 / 6,244,520 (80.95%) | 76.207 / 66.710 ms | 0.875430 | 0.882927 |

Twelve measured pairs per case gave 10.65% and 12.46% median paired savings, with the liveness replay outside timing. Independent CPU readback authenticated 80 sources, four raw 17-field partial buffers, four plans, two flag arrays and four checkpoints. Both routes matched exact loss, float RGB, all five gradients, packed order, all optimizer tensors and full checkpoint bytes. Native boundary and ordered-cancellation witnesses passed. The worker admitted at 0%/10%, with 52% minimum free memory and 630,590,338 bytes maximum observed active plus cache. The lease closed. Only the two prepared training targets were read.

- Native receipt SHA-256 `8acf1ed239cb376ca07d32ae3e9dcd8a5cc3d9afc9b5fb5797742ae717b8412f`
- Independent CPU audit SHA-256 `a019f137f0ffe02298148b66995698c31e8bdcb03285714c18f387f9362e26f8`

Advance to independent Room fixed states and then sustained and cold recovery qualification before integration. [Contract](PHASE401_KITCHEN_SUBGROUP_LIVENESS_CONTRACT.md) · [Attribution](PHASE399_RASTER_BACKWARD_PROFILE_RESULTS.md)
