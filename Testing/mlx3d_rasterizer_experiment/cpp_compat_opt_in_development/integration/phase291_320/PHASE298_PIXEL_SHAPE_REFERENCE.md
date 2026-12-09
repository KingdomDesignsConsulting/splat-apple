# Phase 298 CPU pixel-shape derivative

A poorly conditioned projected covariance can make a small 3D shape gradient depend on cancellation between large accumulated 2D conic terms. This diagnostic computes the gradient for one Gaussian directly at each contributing pixel, then sums the results in fixed order. It covers the three log scales and four raw quaternion components. It leaves forward projection, training, checkpoints and tile lists in the selected trainer untouched.

For a centered pixel displacement $r$, write the projected axes as columns of $A$, the covariance as $C=A A^T+0.3 I$, and $v=C^{-1}r$. Differentiating the pixel power gives $d(-r^T C^{-1}r/2)=v^T dA A^T v$. For log scale $i$ this simplifies to $(v^T A_i)^2$. For each raw quaternion component, differentiate the normalized quaternion and the three rotated axes before accumulating. The implementation evaluates the inverse action in the left singular basis of the projected factors. It accepts signed RGB cotangents.

The small whole-render fixture uses three partially occluding Gaussians, two nonuniform signed cotangents, and independent central differences for 42 components. The maximum absolute difference was 1.28e-9 against a gate of 3e-8 absolute plus 5e-6 relative. A separate CPU float32 evaluation checks the contraction after the axes, discrete support and pixel weights have been computed in float64.

From the active checkout:

```sh
p=Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration/phase291_320
conda run -n splat_apple python "$p/audit_phase298_pixel_shape.py"
```

Add one `--case <Phase-297-worker.json> <original.private.splat>` argument per captured worker to check the original cases on CPU. The reader binds the checkpoint and capture digests to the worker receipt, validates the internal checkpoint payload and verifies the Gaussian and parent IDs. The private capture sits next to its worker JSON. For each case, the script reports the reconstructed support's RGB discrepancy, the independently complex-stepped local shape derivative, direct contractions in float64 and float32, and the native gradient range measured across the separate ordinary steps. Captured conics also support a sensitivity check in which their rounded values are used in the inverse differential. Raw images, checkpoint tensors and captures stay local.

The reference reconstructs threshold and transmittance decisions from the native tile lists in CPU float64. RGB discrepancy measures one consequence of differences from the forward kernel and cannot establish identical internal branch decisions. The two diagnostic passes use different dispatches. The CPU float32 contraction does not measure Metal throughput, complete float32 projection, gradient determinism, or integrated checkpoint continuation.

## Original checkpoint comparison

The [capture audit](phase298_original_shape_audit.json) covers both failed original checkpoints. At Phase 296's row 4084 the direct log-scale-x gradient was 2.4587761e-7, the CPU float32 factored contraction was 2.4587894e-7, and the local derivative using the rounded captured conic was 2.4612611e-7. The eight independently restored native updates produced gradients from 2.9551884e-8 to 3.8068805e-7. At Phase 287's row 4136 the quaternion component at index 2 gave -9.4378920e-7 in the smooth reference and ranged from -9.7859606e-7 to -9.0777263e-7 in the eight ordinary evaluations. Complex-step agreement across all seven components was within 3.44e-15 and 7.17e-17 respectively. The maximum touched-tile RGB differences between captured and reconstructed images were 1.48e-5 and 3.28e-6.

The findings support a native diagnostic with fixed tile assignments and explicit branch capture. First compare fixed-order conic reduction with the current projection adjoint. Then compare direct per-pixel shape contraction on the same accepted contributions. Verify agreement with the independent directional reference as well as repeated Adam updates. The CPU results establish a differential reference under reconstructed support. They do not establish that the current training implementation meets its continuation contract.
