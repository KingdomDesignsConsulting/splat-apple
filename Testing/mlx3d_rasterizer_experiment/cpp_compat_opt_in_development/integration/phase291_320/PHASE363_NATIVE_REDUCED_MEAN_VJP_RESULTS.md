# Native reduced world-mean pullback on Apple M4

One guarded worker executed the private Metal kernel against both retained Phase 355 projected-gradient routes and both cotangents. It selected only the conditioned row 4056 in each 4,096-row input. It preserved the other 4,095 rows byte for byte. The separate four-row control selected the rotated near-plane anisotropic row and preserved the ordinary, well-conditioned near-plane and forced determinant-floor fallback rows, including negative zero.

The archive was reopened and checked against the independent FP64 derivative using the exact captured projected cotangent. Each ratio divides the component error by the unchanged absolute-plus-relative tolerance. A maximum ratio up to one passes.

| Retained route and cotangent | Stage-local maximum ratio | Fixed-native-forward full product | Fully FP64 world-projected product |
| --- | ---: | ---: | ---: |
| Atomic loss | 0.00284 | 0.0129 | 2.209 |
| Deterministic loss | 0.0233 | 0.0295 | 2.229 |
| Atomic signed | 0.101 | 0.884 | 17.802 |
| Deterministic signed | 0.227 | 0.940 | 17.927 |

Unlike the Phase 362 CPU emulator's narrow deterministic signed miss, the actual isolated Metal result passed the captured fixed-native-forward signed comparison for both routes. Its deterministic signed y value was 4.55341864 against 4.55466240, an absolute error of 0.00124376. The pure float64 world-projected comparisons remain outside the tolerance. This fixed-input probe leaves the forward projection, raster, optimizer and checkpoint paths outside execution. The Phase 349 qualification failure remains recorded.

Five warmed evaluations per case produced exactly repeated bytes. The measurements spanned 0.180–0.295 ms for the four retained cases, including synchronization. The per-case median range was 0.181–0.207 ms and the first evaluation of the first case was 97.234 ms, including initial setup and compilation. Peak MLX allocator bytes were 786,600 and observed process RSS was 97,550,336 bytes. Both admission readings were 0% under the shared 15% ceiling, with 60% minimum sampled free memory.

The verifier checks the complete run manifest against Git tree `6b3b55ff716cd1ad1fd8b3c32f9db6ebcc686d67`, reopens the worker/log bindings, and compares the retained native output archive to the original Phase 355 capture. One conditioned witness and three bypass controls qualify the probe's numerical isolation. A future signed margin experiment can test a per-pixel fixed-order directional contraction on the same forward before any runtime backend or training qualification.

[Experiment contract](PHASE363_NATIVE_REDUCED_MEAN_VJP_CONTRACT.md) · [Native readback](phase363_native_mean_vjp_readback.json)
