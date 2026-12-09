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
