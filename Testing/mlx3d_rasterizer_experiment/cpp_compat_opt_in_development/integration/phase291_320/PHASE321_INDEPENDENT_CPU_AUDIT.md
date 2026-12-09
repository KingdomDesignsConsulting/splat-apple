# Phase 321 independent CPU checks

The full-population candidate preserves the selected forward compositor and replaces floating-point atomic additions in its backward raster pass with tile-local sums and ordered per-Gaussian reductions. Ten per-interaction fields convey projected position, conic, opacity, and color cotangents. Seven additional fields carry direct log-scale and raw quaternion tangents. The selected world-mean adjoint still chains through the rounded conic representation. The opacity and color fields also use the common deterministic per-interaction reduction.

The CPU test covers five fixed-list scenes and signed RGB cotangents. It reconstructs the projection, bounds and depth ordering independently. It checks the analytic projected-space compositor adjoint against central differences of the separate full-image forward implementation, then chains the projected cotangents through an independent CPU projection difference. It includes a translated and rotated camera, unequal focal lengths, an exactly zero raw quaternion, partial edge tiles, invisible Gaussians, an empty population, alpha cutoff and early termination. Both overlap scenes have more than 960 cutoff events. The dense fixture has 337 transmittance terminations. The CPU test passed.

The physical contract compares all five integrated gradient fields to this oracle using the declared numerical bounds. It compares the frozen and candidate forward RGB byte for byte, checks for exact zero gradients outside the interaction list, and detects any changed output bytes across four identical signed-upstream dispatches. The CPU test exercises forward and derivative contracts at fixed tile membership. Physical dispatch evidence is required for the paired M4 recovery conclusions.

## Original-row conditioning

The projected axes are (A), their covariance is (C=AA^T+0.3I), and the candidate rotates to the longest axis before whitening. The second Cholesky pivot is computed from the nonnegative Cauchy–Binet determinant terms. This avoids a subtraction between two large, nearly equal products in the anisotropic cases. Both the centered pixel and each projected axis or axis tangent are whitened, so their dot product is the required contraction against (C^{-1}).

Using stored Phase 299 Metal pixel weights, a CPU float32 whitening and contraction of the two original rows passed all 28 declared shape-gradient comparisons against the float64 SVD reference. Input identities are the Phase 297 captures and Phase 299 private weights pinned in their existing reports. The observed maxima were:

| Original | Upstream | Maximum absolute error | Fraction of permitted error |
|---|---|---:|---:|
| Phase 296 | Loss | 1.996e-10 | 0.005003 |
| Phase 296 | Signed | 1.643e-10 | 0.0009195 |
| Phase 287 | Loss | 1.230e-11 | 0.0001779 |
| Phase 287 | Signed | 4.080e-12 | 0.0001259 |

This check rounds already assembled high-precision projected axes and tangents to float32. It models conditioning in the basis and contraction. Native assembly, subgroup sums, simultaneous gradients and the optimizer sequence require separate physical checks. The frozen inverse can reach its determinant floor under float32 rounding even though the smooth covariance has a determinant of at least 0.09. The implementation routes those rows to the original inverse adjoint with the fixed-order conic cotangent. Equality at the nondifferentiable clamp boundary follows the selected implementation.

## Capacity and remaining evidence

The candidate allocates seventeen float32 partials per admitted tile–Gaussian interaction. At two million interactions that is 136,000,000 bytes, or 129.70 MiB. The index keys require 16,000,000 bytes, with a further 8,000,000 bytes if the sorted indices are 32-bit. Sort workspace and any simultaneous upstream buffers contribute to the measured peak. At 100,000 Gaussians the 36-float factor and 17-float reduced output buffers account for another 21,200,000 bytes before allocation overhead. This is a capacity calculation and the actual resident and cached peaks require the traces.

Every group lane traverses the same interaction range. Partial edge tiles suppress invalid pixel reads while preserving group synchronization. Per-Gaussian reductions sum by unique Gaussian/interaction keys. The fixed subgroup layout assumes the qualified M4 SIMD width. The pinned MLX 0.32.4 API guarantees stable argsort. The existing Gaussian-major prefix expansion therefore gives ascending Gaussian-row order at equal packed keys. Phase 322 documents a distinct depth-field overflow in that packing. Temporal reproducibility remains an empirical question when the graph or runtime changes. Mean-gradient sensitivity, loss backprop, Adam, and population selection must be checked in complete restores across multiple steps and edits.

## Reproduction

Run from the active checkout with the pinned `splat_apple` interpreter and repository root on `PYTHONPATH`.

```sh
d=Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration
PYTHONPATH="$PWD" python "$d/phase291_320/audit_phase321_population_reference.py"
PYTHONPATH="$PWD:$d" python "$d/phase291_320/audit_phase321_whitening.py" \
  "$capture" "$weights" \
  "$checkpoint" "$identity" "$row"
```

Set those variables to the saved input locations, original checkpoint identity and row for the case being audited. The original replay rows are 4084 and 4136. Paths, identities, and relevant content hashes are in the [Phase 297 replay](PHASE297_ORIGINAL_CHECKPOINT_REPLAY.md) and the [Phase 299 independent audit](phase299_independent_native.json).
