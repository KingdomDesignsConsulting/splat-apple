# Projected radius and actual edge support

The corrected prepared renderer qualifies projected rows by camera depth above 0.01. The projector derives a nominal radius from three times the major-axis standard deviation and caps that radius at 1,000 pixels to bound work. Both bounded planners independently clamp the lower and upper tile indices on each axis. A visible projected row can therefore occupy an edge tile when its nominal radius square misses the whole image. The saturated-key planner preserves this footprint behavior.

The Metal compositor receives tile membership, the underlying conic and opacity. Its alpha function accepts a listed pixel when `1 − exp(−o exp(−s/2))` reaches `1/255`, where `s` is squared Mahalanobis distance and `o` is the sigmoid opacity. It also stops before a contribution that would reduce transmittance below `1e−4`. The ideal alpha threshold corresponds to `s ≤ 2 log(o / −log(254/255))` for positive conics and sufficient opacity. This can extend beyond three standard deviations. The 1,000-pixel cap bounds planning geometry and leaves the conic in its original scale.

## Measured witness

Phase 355's authenticated native capture places stable ID 5051 at image position (15990.86, 6565.59) for a 256 × 192 raster. The capped nominal square begins at (14990.86, 5565.59), and its uncapped nominal radius calculated from the captured covariance is about 119,960 pixels. The actual native list contains this row only in bottom-right tile 191. Its alpha range there is 0.08817–0.10950, and it contributes at all 256 pixels after applying the captured list's transmittance. A hypothetical per-pixel alpha evaluation before occlusion also qualifies the row across all 49,152 raster samples.

A CPU float64 replay used the 944 captured interactions in tile 191, preserving their actual order. It reproduced the captured GPU RGB within 5.275e−6 absolute. The same replay with only the witness removed changed all 256 output pixels and 630 of their 768 RGB8 channels. The greatest unquantized channel difference was 0.01838. Removing the assigned row also removes its local contribution to the training gradient.

## Raster edge controls

The 32 × 16 controls use a unit standard deviation on both axes and nominal radius of three pixels. All six cases receive a tile under the existing clipped bounds. The overlap columns describe the nominal square against the continuous half-open viewport and the extent of the renderer's integer pixel centers.

| Projected center x | Continuous overlap | Integer sample extent overlap | Pixels passing the alpha threshold |
| ---: | --- | --- | ---: |
| −4 | No | No | 0 |
| 35 | No | No | 0 |
| −2 | Yes | Yes | 8 |
| 33 | Yes | Yes | 8 |
| −3.10 | No | No | 3 |
| 34.05 | Yes | No | 3 |

Keep the qualified tile lists, forward images and population policy while testing numerical stabilization. A geometric pre-clip exclusion would be a new rendering and training policy. An opt-in candidate would need a distinct identity and paired qualification covering edge RGB, signed gradients, resource limits, restart and reconstruction quality.

A future workload optimization could use a conservative upper bound to prove that a listed interaction falls below the native alpha threshold at every assigned pixel. That proof would need to cover float32 rounding, opacity and conic bounds, and preserve the existing depth normalization and sort order. Fewer admitted interactions can also change which inputs fit the two-million interaction cap. These questions can be studied independently of geometric exclusion.

[Source-safe replay and controls](phase366_footprint_support_readback.json) · [Native witness evidence](PHASE355_CONDITIONED_VJP_RESULTS.md)

From the active checkout with the retained private capture, run the independent NumPy audit with the pinned project interpreter.

```sh
d=Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration
p="$PWD/results/phase291-320"
python "$d/phase291_320/audit_phase366_footprint_support.py" \
  --capture "$p/phase355-conditioned-vjp-20261209-171202_artifacts/phase355_native_capture.npz" \
  --out "$p/phase366-support-$(date +%Y%m%d-%H%M%S).json"
```
