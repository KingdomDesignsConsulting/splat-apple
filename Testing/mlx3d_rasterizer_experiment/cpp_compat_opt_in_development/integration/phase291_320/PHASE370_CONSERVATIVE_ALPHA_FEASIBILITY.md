# Conservative alpha rejection within the existing tile list

The Phase 366 witness established that a geometrically disjoint radius square can still contribute to the framebuffer. This study evaluates an alpha bound on pixels in each already assigned tile. The original planner still supplies its full depth range, stable sort order, and cap-charged interaction count.

## Bound

For a valid positive-definite symmetric conic, write the shader's squared distance as

```text
q(x,y) = a x² + 2 h xy + c y², where h = (q01 + q10)/2.
```

Offsets range over the rectangle of actual integer pixel centers minus the projected center. The right and bottom edges stop at the final image samples, including partial tiles. A continuous lower bound over this rectangle also applies to its discrete samples. If the rectangle includes the center, its minimum is zero. Otherwise a minimizer lies on an edge. At fixed `x`, choose `y = clamp(−h x/c, y_min, y_max)`. At fixed `y`, use the corresponding clamped `x`. The tangent plane at each candidate point is a global lower bound by convexity. Its minimum occurs at the rectangle corner chosen by the gradient signs. Taking the maximum of the four tangent bounds limits sensitivity to the approximate edge optima. A cheaper completed-square bound is the larger of `(ac − h²) min(x²)/c` and `(ac − h²) min(y²)/a`.

The feasibility calculation deducts a rounding margin of `γ12 S + 2⁻³⁶`, where `u = 2⁻²⁴`, `γ12 = 12u/(1 − 12u)`, and `S = |a| X² + (|q01| + |q10|) XY + |c| Y²` for maximum absolute offsets `X, Y`. The magnitude guard limits offsets and coefficients to `2³⁰`, retains nonfinite or uncertain positive-definiteness cases, and keeps possible quadratic intermediates below float32 overflow. The absolute-term margin accounts for cancellation. This is a feasibility model for bounded algebraically equivalent float32 evaluation with ordinary rounding and bounded underflow.

For a positive power `p = −q/2`, the existing shader returns zero. For the remaining branch, clamp the distance lower bound to zero and compare an ideal opacity-weighted exponential upper bound to `−log1p(−τ/2)`, with `τ = float32(1/255)`. The margin reserves half the shader cutoff for the exponential and subtraction stages. For example, a proven absolute error of at most `2⁻¹¹` for each native exponential, ordinary float32 multiplication and nonnegative attenuation would fit within the reserved margin. Native testing still needs to establish the compiled arithmetic and error contract for forward and backward. At one synthetic near tie, the nominal full-cutoff model proposed deletion and the explicit margin retained the lane. Its native classification is unestablished.

## CPU evidence

The study authenticated the exact P364 checkpoints and selected cameras. It read model and camera metadata without source images or target pixels. The exhaustive CPU predicate check evaluated every integer pixel of every proposed omission in both float32 shader emulation and float64. The highest observed alpha stayed below 0.001961 against the 0.003922 cutoff. Both active offscreen P364 witnesses retained all their assigned tiles.

| Measure | Kitchen camera 49, step 600 | Room camera 138, step 121 |
| --- | ---: | ---: |
| Original cap-charged interactions | 668,797 | 64,085 |
| Proposed by completed-square bound | 295,614 | 18,214 |
| Proposed by tighter tangent bound | 382,290 | 18,856 |
| Proposed raw fraction | 57.16% | 29.42% |
| Pixels checked across proposed omissions | 97,866,240 | 4,827,136 |
| Sampled reachable alpha calls proposed removed | 60.48% | 4.90% |

The reachable estimate replays saturated depth sorting, stable input order on ties, and transmittance termination in 48 evenly spaced tiles per camera. It measures candidate work before any filter overhead. Nine synthetic controls cover empty left and right edges, the bright three-sigma tail, a partial tile, an ill-conditioned diagonal, a cutoff tie, a below-cutoff margin case, a low-opacity row and an indefinite conic.

Keep the current runtime. The gap between raw and reachable work on Room makes a general throughput gain uncertain, and the bound adds arithmetic to each considered row-tile pair. This CPU study establishes neither exact native branch equivalence nor net speedup. Any later candidate should account for the original two-million cap before excluding anything, preserve global depth normalization and surviving order, and prove forward and backward branch equivalence at the pinned native float and exponential settings.

[Source-safe feasibility receipt](phase370_alpha_pruning_readback.json) · [Endpoint selection](PHASE364_CONDITIONING_CENSUS.md) · [Geometric exclusion witness](PHASE366_FOOTPRINT_SUPPORT.md)

Use the same private metadata arguments as the Phase 364 reproduction. Replace its script name with `audit_phase370_alpha_pruning.py` and choose a new report path.
