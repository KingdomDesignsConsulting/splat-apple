# Phase 409 · Exact fixed-width SSIM filter screen

The Phase 407/408 profiles must both pass exactness. Loss plus image VJP must lead both eligible states in at least one scene. The earlier direct RGB pullback and filter reuse missed cost gates. Here only the forward pair of grouped convolutions changes. Keep the Phase 387 custom three-lane pullback, weights, packing, scalar objective and reduction order. Freeze the derived source hash and four generated shader hashes before admission. No installed package or default change.

## Predeclared decision

Use one isolated M4 worker with NumPy default_rng seed 409. In order, use float32 five-lane NHWC extents 480 × 640 and 256 × 384, three channels. Test ordinary uniform [0,1), signed twice-uniform minus one and six-pixel border with zero interior and signed corner sentinels. Compare the horizontal and vertical axes separately with the pinned MLX grouped convolution and Gaussian window (11 taps, sigma 1.5). Use the stock horizontal output for both vertical inputs. Require identical shapes, finite outputs and zero unequal float32 bit patterns in all 12 comparisons. If unequal, report counts and test separate float32 multiply and add on CPU for diagnosis only. Any mismatch blocks this implementation from integrated timing. Each output is at most 18,432,000 bytes with no threadgroup scratch. No image or checkpoint inputs are needed for the numerical witness.

Keep the Phase 407 host and legacy checks, machine-wide exclusive lease, inherited ownership, two consecutive utilization readings ≤15% at least two seconds apart, free memory ≥20%, thermal checks, four-second settling, 6 GiB cache and 13 GiB observed active plus cache. No raster interactions in this screen. Preserve all campaign limits for later training. Contention is incomplete. No speed, training parity or cross-device inference from this gate.

## Reproduction

Use the Phase 407 environment and fresh private paths from Phases/active. Run the native command only after source freeze, independent review and lead admission clearance.

```sh
umask 077
d=Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration
p="$PWD/results/phase291-320"
export PHASE409_P407_REPORT="$p/phase407-kitchen-20261214-075803.json"
export PHASE409_P408_REPORT="$p/phase408-room-20261214-075803.json"
run_id="$(date -u +%Y%m%d-%H%M%S)"
python -B "$d/run_phase409_fixed_filter.py" --cpu-preflight --out "$p/phase409-filter-cpu-$run_id.json"
python -B "$d/run_phase409_fixed_filter.py" --attest-m4 --out "$p/phase409-filter-$run_id.json"
```
