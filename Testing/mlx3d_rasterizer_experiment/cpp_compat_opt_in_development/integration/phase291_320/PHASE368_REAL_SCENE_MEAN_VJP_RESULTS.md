# Two real-scene mean pullback witnesses on Apple M4

The directional per-pixel formulation passed both frozen scenes under the native loss cotangent and the fixed signed cotangent. The reduced formulation passed Room and Kitchen's loss cotangent, then missed Kitchen's signed world-mean tolerance. The classifier and shared GPU guards passed for both serialized workers. The supervisor's PASS records execution and evidence integrity.

| Scene and cotangent | Reduced, stage-local | Reduced, fixed-native-forward | Directional, fixed-native-forward | Directional, pure FP64 projection |
| --- | ---: | ---: | ---: | ---: |
| Kitchen loss | 0.00335 | 0.0324 | 0.00289 | 0.0980 |
| Kitchen signed | **2.887** | **8.601** | 0.405 | **64.061** |
| Room loss | 7.51e−7 | 2.71e−6 | 2.65e−6 | 9.15e−7 |
| Room signed | 0.000298 | 0.000130 | 0.000137 | 0.000821 |

Each number is the largest component error divided by the original 8e−6 absolute plus 3e−4 relative tolerance. At most one passes. Independent central differences converged for every comparison.

Kitchen's directional signed world x derivative was −0.26637003 against −0.26633445 on the fixed native forward. The reduced result was −0.26709050. An independent stage decomposition found −0.0005017 of the reduced x miss arose between the FP64 raster-derived cotangent and the captured projected cotangent, followed by −0.0002542 in the reduced pullback on the captured cotangent. The native directional path addresses the candidate-level fixed-forward error. The pure FP64 world-projected check still fails on Kitchen signed even though the compared raster branch masks agree.

The native ordered lists reproduced the frozen census support. Kitchen had 668,797 scene interactions and 256 active witness pixels in one tile with no preceding layer. Room had 64,085 scene interactions and 4,096 active witness pixels in 16 tiles with 1,090 preceding memberships across those tiles. The verifier reopened every directional lane and tile partial. Alpha cutoffs passed, active flags exactly matched the ordered FP64 reference, and ascending float32 tile sums reconstructed the reported vectors. All directional nonwitness parameter bytes and reduced unselected bytes matched their respective original arrays. Room's reduced kernel marked two eligible rows, including the one frozen witness. Only the witness qualified numerically.

The workers read two authenticated packed training frames. No raw, development or final image was read. The corrected forward matched the existing renderer exactly in each worker. No optimizer state changed and no checkpoint was written. Minimum sampled free memory was 59%. Peak observed MLX allocation was 228,112,748 bytes and maximum observed process RSS was 349,093,888 bytes. Both workers used the original shared 15% admission ceiling. The source audit verified every frozen file against Git tree `bdbb81830b5b9056b3fbc46c9091d9574dc965b7`.

The directional formulation is the qualifying fixed-forward candidate on these two witnesses. Runtime integration, whole-training recovery and the projection accuracy issue require separate work.

[Experiment contract](PHASE368_REAL_SCENE_MEAN_VJP_CONTRACT.md) · [Reopened native readback](phase368_real_scene_mean_vjp_readback.json)
