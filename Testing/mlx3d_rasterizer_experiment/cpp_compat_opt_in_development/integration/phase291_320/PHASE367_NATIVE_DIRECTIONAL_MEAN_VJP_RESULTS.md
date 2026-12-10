# Phase 367 native directional mean contraction

The isolated Metal derivative passed both fixed-native-forward FP64 comparisons on the retained Gaussian and tile. The signed comparison had greater margin than the reduced Phase 363 pullback on the same capture. The loss comparison had less margin. All fixed-input comparisons in the table passed.

| Fixed-native-forward mean error | Phase 363 atomic projected terms | Phase 363 deterministic projected terms | Phase 367 directional |
| --- | ---: | ---: | ---: |
| Actual loss, maximum fraction of tolerance | 0.01287 | 0.02950 | 0.05035 |
| Signed cotangent, maximum fraction of tolerance | 0.88390 | 0.93992 | 0.33411 |

Directional absolute errors were 4.61e−7 for loss and 3.71e−4 for signed. The earlier reduced Metal tests passed their separate stage-local comparisons with the exact native projected cotangents. The directional calculation combines raster and projection derivative terms before summation. Its independent check lifted the retained Metal factors and d_power values and reconstructed each pixel's directional gradient. The largest lane difference was 7.81e−9 for loss and 3.71e−5 for signed. Summing the captured lanes in CPU float64 differed from the native totals by at most 2.45e−10 and 1.99e−7 respectively.

The fully float64 projection and compositor are a separate comparison. The directional result exceeded that tolerance by factors of 2.250 for loss and 17.295 for signed. The reduced native results also exceeded that comparison. Both probes retain the original rounded forward projected inputs.

All 256 witness pixels were active. Native alpha ranged from 0.08816 to 0.10949. Three repeats were byte-identical. Each baseline combination preserved the other 4,095 rows byte for byte, and the ordinary, near-plane well-conditioned and forced-floor bypass controls passed. The worker entered at two 0% GPU readings under the shared 15% guard. It opened no dataset images and performed no optimizer updates. This establishes a margin difference on one conditioned witness. Independent real-camera evidence is required before selecting a production pullback.

The native kernel source was published in GitHub commit 85699d9a7a99dc4a131fb74c39be2b901d145490 at tree 1ec9cd8249ad7a3a2dd84751a0ba3262a6f8706f. The private capture and supervisor digests are in the readback.

```sh
d=Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration
python "$d/phase291_320/audit_phase367_directional_mean_vjp.py" --report "$RAW_REPORT" --out "$READBACK"
```

[Acceptance contract](PHASE367_NATIVE_DIRECTIONAL_MEAN_VJP_CONTRACT.md) · [Independent readback](phase367_native_directional_readback.json)
