# Phase 423 · Separable filter adjoint exactness

Phase 418 routes both Room states to loss and image VJP. Authenticate both Phase 417 and 418 workers. Screen one deterministic three-lane grouped convolution input adjoint family. Preserve Phase 409 forward, loss arithmetic, five-lane packing and target stop-gradient. Replace only the Phase 387 three-lane convolution pullback. For each output and each axis, read offset d with zero padding and use the channel's tap 5 − d. Accumulate eleven explicit float32 FMAs. The adjoint applies vertical before horizontal. Maximum output per axis is 11,059,200 bytes, with no threadgroup scratch.

## Locked gate

- Use seed 423 with NumPy default_rng for float32 three-lane NHWC tensors, three channels, first 480 × 640 then 256 × 384. Run ordinary uniform [0,1), signed twice-uniform minus one, signed 1% sparse, and signed six-pixel borders with zero interior and signed corner sentinels.
- Compare against MLX input VJP of the original grouped filters for each isolated axis and their composition, reusing the input as cotangent. Also compare the actual Phase 409 objective and complete image gradient using planes zero and one as image and target. Check shape, finiteness and every float32 bit, including signed zeros.
- Preregister two global source offset orders, ascending first and descending second. Evaluate both on all eight inputs. Select the first order having zero differing values in every comparison. No per-axis or per-size mixing. If neither passes, reject without training or timing.
- One fresh worker with Phase 412 detection, exclusive shared inherited lease, two consecutive utilization readings ≤15% at least two seconds apart, ≥20% free memory, thermal and process checks per case, 6 GiB cache, 13 GiB active plus cache, and four-second settling. Stop on instability or resource violation. Busy admission is incomplete. No source or evaluation images, no raster interactions, no release or speed claims.

## Reproduction

Use the pinned Phase 417 environment from Phases/active. Native commands require independent preflight review, a source freeze and lead queue clearance.

```sh
umask 077
d=Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration
p="$PWD/results/phase291-320"
export PHASE423_P417_REPORT="$p/phase417-kitchen-20261214-090904.json"
export PHASE423_P418_REPORT="$p/phase418-room-20261214-091147.json"
run_id="$(date -u +%Y%m%d-%H%M%S)"
python -B "$d/run_phase423_filter_adjoint.py" --cpu-preflight --out "$p/phase423-adjoint-cpu-$run_id.json"
python -B "$d/run_phase423_filter_adjoint.py" --attest-m4 --out "$p/phase423-adjoint-$run_id.json"
```
