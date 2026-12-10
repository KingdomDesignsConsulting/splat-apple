# Phase 365 signed mean-gradient product decomposition

The retained projected gradients, transported through the same smooth float64 projection, reached 0.783 times the signed tolerance for the atomic route and 1.132 for the deterministic route. The values exclude additional arithmetic error in the native projection reverse pass. The CPU decomposition held the native raster inputs and the independently established active branches fixed.

| Per-pixel terms and accumulation | Loss error as fraction of tolerance | Signed error as fraction of tolerance |
| --- | ---: | ---: |
| Float64 reference terms and float64 sum | <0.001 | <0.001 |
| Reference terms rounded to float32, serial sum | 0.241 | 3.012 |
| Reference terms rounded to float32, compensated sum | 0.012 | 0.094 |
| Reference terms rounded to float32, eight modeled SIMD group sums and serial subtotals | 0.024 | 0.118 |
| Modeled float32 raster terms, float64 sum | 0.065 | 0.347 |
| Modeled float32 raster terms, eight modeled SIMD group sums and serial subtotals | 0.056 | 0.789 |
| Modeled float32 raster terms, float32 mean contraction before the same group sums | 0.082 | 0.485 |

The kernel-style float32 model changed no active decisions relative to the independently reconstructed tile. At the conditioned Gaussian, its maximum power and alpha differences were 2.627e−4 and 2.444e−5. The Gaussian contributes one tile interaction, so no cross-tile accumulation enters this comparison. Float32 term arithmetic shifts the gradient even with a float64 sum. Accumulation order can enlarge or reduce the shift. The modeled SIMD tree and uncontracted CPU expressions leave the exact device contribution unresolved.

The derivative-only directional comparison projects each pixel's center and conic contributions to the three world-mean coordinates before summing. This reduced sensitivity to accumulation order in the CPU model. It uses the smooth world Jacobian computed independently in float64 and rounds its coefficients for the float32 contraction. It does not validate a native implementation of that Jacobian. Forward projection, raster inputs, membership, and other parameter gradients were held fixed. No new GPU work was performed, and the Phase 349 and Phase 362 product results remain as recorded.

```sh
d=Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration
python "$d/phase291_320/audit_phase365_signed_product.py" --phase355-report "$PHASE355_RAW" --out "$READBACK"
```

[Preregistered contract](PHASE365_SIGNED_PRODUCT_DECOMPOSITION_CONTRACT.md) · [CPU readback](phase365_signed_product_readback.json)
