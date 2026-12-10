# Numerical isolation for the conditioned mean pullback

For each native projected cotangent from Phase 355, the analytic float64 pullback agrees with independent central differences of the smooth world projection. The covariance determinant was 2.94806555e13 in the actual float32 calculation. Re-evaluating the determinant of those captured entries in float64 gives 2.94786019e13. Reconstructing covariance directly from the world parameters in float64 gives 2.95376591e13.

Differentiating the adjugate quotient with the captured covariance and float32 denominator as anchors, while holding the captured projected cotangent, still misses the smooth world reference. The deterministic mean error was 2.462e−5 for the loss and 0.02924 for the signed probe. Using the captured conic in the quotient correction gives 2.492e−5 and 0.02960. Using the inverse shortcut with that conic gives 2.750e−5 and 0.03271. The three choices define different derivatives for the rounded forward state.

A separate control used independent float64 per-pixel contributions computed at the native projected inputs and active membership. The projected terms were rounded and accumulated in float32, followed by an identical float64 world pullback. Sequential accumulation gave 0.241 times the unchanged tolerance under the loss and 3.012 under the signed probe. A balanced pairwise sum gave 0.0347 and 0.0941. These are CPU sum orders over controlled terms. They do not reproduce Metal's per-pixel arithmetic or prove its summation order.

Use the Phase 355 report path and production input environment from the earlier contract. The readback authenticates the native capture before the CPU-only comparison.

```sh
d=Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration
python "$d/phase291_320/audit_phase362_mean_transport.py" --phase355-report "$PHASE355_RAW" --out "$READBACK"
```

[Readback](phase362_mean_transport_readback.json)
