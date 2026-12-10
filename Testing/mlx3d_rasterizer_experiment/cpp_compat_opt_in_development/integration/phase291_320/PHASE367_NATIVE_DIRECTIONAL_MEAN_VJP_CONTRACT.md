# Phase 367 isolated native directional mean-gradient diagnostic

Reuse the exact Phase 355 native projected inputs, near-plane Gaussian 5051 at row 4056, single tile 191, and captured loss and signed image cotangents. Compare with the authenticated Phase 363 reduced native diagnostic, whose fixed-native-forward signed product passed on this capture. Phase 367 measures numerical margin around the same conditioned case. The pure FP64 world-forward comparison remains separate. Neither method changes the selected trainer.

Launch one selected Metal tile. Use the existing projected renderer's alpha helper. Retain the actual list and reconstruct the existing alpha cutoff, early termination, prefix transmittance and suffix color. Validate all 256 active witness pixels against the independent Phase 355 reference, and archive the tile-local directional values, alpha, power and activity mask. This dispatch has no forward render, optimizer update or source-image access.

Reuse the qualified Phase 363 eligibility and compensated whitening factors. Let δ be the pixel offset, M the projection Jacobian, Q the captured native conic, U the smooth stable whitener, A the projected axes, and Dⱼ their world-mean derivative. Form the native image-center contribution using M and Q. Combine it with the covariance derivative per active pixel before accumulation. The latter is d_power times the sum over axes k of dot(Uδ, UAₖ) times dot(Uδ, UDⱼₖ). The native conic and captured opacity remain the inputs to alpha and d_power. Each threadgroup uses eight SIMD lane sums followed by ordered addition of eight subtotals, matching the existing tile topology. There is only one interaction for the witness, so a second grouping reduction is unnecessary.

Require byte-identical native repeats for both cotangents and byte-identical output on all nonwitness rows, including signed-zero control values. Require bypass on ordinary depth, near-plane well-conditioned and forced determinant-floor cases. Preserve actual checkpoint, image, list and unrelated parameter paths. The primary product gate is 8e−6 absolute plus 3e−4 relative error per mean component against the authenticated Phase 355 fixed-native-forward FP64 world reference, for both signed and actual-loss cotangents. A completed diagnostic records either numerical result without rerunning. It cannot qualify additional scenes, a throughput improvement, the default trainer or a forward renderer.

Use one worker under the shared 15% admission ceiling with the unchanged memory and interaction limits. Raw captures remain local.

```sh
d=Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration
p="$PWD/results/phase291-320"
export PHASE367_CAPTURE="$p/phase355-conditioned-vjp-20261209-171202_artifacts/phase355_native_capture.npz"
export PHASE367_REDUCED_REPORT="$p/phase363-reduced-mean-vjp-20261209-172153.json"
python "$d/run_phase367_directional_mean_vjp.py" --cpu-preflight --out "$CPU_PREFLIGHT"
python "$d/run_phase367_directional_mean_vjp.py" --attest-m4 --out "$RAW_REPORT"
```
