# Near-plane world-mean pullback arithmetic

Phase 355 identified world-position gradient error after the projected raster cotangent. The source-only Phase 362 CPU emulator consumes the exact private Phase 355 projected arrays and cotangents. It diagnoses a reduced post-raster world-mean pullback. The captured forward, loss, tile plan and original shape, opacity and SH routes are inputs to the analysis. No production code or native kernel changed.

## Derivative

Let B be the quaternion world rotation times diagonal Gaussian standard deviations, M the camera-space perspective Jacobian composed with camera rotation, and A = M B. The projected covariance is C = A Aᵀ + 0.3 I. For each world coordinate j, differentiate M analytically to obtain Dⱼ = (∂M/∂mⱼ) B. With camera rotation rows rₓ, rᵧ and r𝓏 and vᵢ = rᵢ − (xᵢ/z) r𝓏, the i-th row derivative is

```text
∂Mᵢ/∂mⱼ = −(fᵢ/z²) [ r𝓏ⱼ vᵢ + vᵢⱼ r𝓏 ]
```

Use the Phase 321-style longest-axis rotation and Cauchy–Binet determinant to construct whitening transform U, with C⁻¹ = Uᵀ U. For the existing reduced image-center cotangent g and conic cotangent G, the proposed mean pullback is

```text
dL/dmⱼ = (Mᵀ g)ⱼ − 2 ⟨ (U sym(G) Uᵀ)(U A), U Dⱼ ⟩.
```

The formula applies −C⁻ᵀ G C⁻ᵀ through rotated factors rather than differentiating the selected float32 adjugate and determinant. The emulator uses captured float32 depth and reconstructs x/z and y/z from captured projected centers. Its Cauchy–Binet cross-products emulate the two compensated float32 FMA operations already used by the deterministic shape factors. The candidate cost is linear in Gaussian count after reduction, independent of tile interaction count.

## CPU selection and acceptance

A row is eligible only when visible with native depth in (0.01, 0.02], the selected determinant did not floor, and 0 < det(C)/tr(C)² ≤ 2⁻¹⁵ as estimated from the observed float32 covariance. Compute the normalized determinant from entries divided by trace. Gate decisions and covariance numerics remain diagnostics outside the selected subset. Unselected rows use the original branch unchanged. The native follow-up must establish byte parity on unaffected rows, including signed zeros, and record eligibility counts.

The emulator requires the unchanged Phase 355 tolerances of 8e−6 absolute plus 3e−4 relative on each stage-local world-mean component under the exact native projected cotangent. An independent float64 world projection provides central differences at 1e−6 and 5e−7; it must converge at 2e−7 absolute plus 2e−4 relative. Both captured cotangents are recorded, as are an ordinary control, a near-plane well-conditioned control, and a distinct rotated near-plane anisotropic control. A forced determinant-floor flag excludes the conditioned control.

| Captured route and cotangent | Original maximum stage-relative tolerance ratio | Emulator maximum stage-relative tolerance ratio | Emulator maximum fixed-native-forward product tolerance ratio |
| --- | ---: | ---: | ---: |
| Atomic, native loss | 2.971 | 0.0255 | 0.0146 |
| Deterministic, native loss | 3.806 | 0.00325 | 0.0496 |
| Atomic, signed | 28.431 | 0.172 | 0.636 |
| Deterministic, signed | 22.943 | 0.0513 | **1.085** |

The deterministic signed product miss remains 0.00148456 absolute on y against the full reference that recomputes the raster cotangent in float64 with native projected inputs. The stage-local calculation using that route's captured cotangent differs from its independent mean reference by at most 7.0483e−5. The fully float64 world-projected forward reference is a separate diagnostic. None of its four full product comparisons passed; retaining the rounded forward can shift the cotangent even when the pullback is stable and active pixel membership stays unchanged. Phase 349 remains failed.

Phase 363 can evaluate an isolated native reduced pullback on the retained witness. Require native stage-local agreement on both cotangents, exact forward and unchanged gradients outside selection, and guard and elapsed measurements. A product candidate must still pass the full fixed-native-input signed reference. If reduced math handles the chain but the raster cotangent still causes a product miss, investigate a separately qualified fixed-order directional mean contraction inside the eligible tile lanes. A forward covariance change requires separate evidence of forward error, new renderer qualification, and backend-bound checkpoint recovery across a scheduled edit and sampler continuity.

```sh
d=Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration
p="$PWD/results/phase291-320"
python "$d/phase291_320/phase362_reduced_mean_pullback.py" \
  --capture "$p/phase355-conditioned-vjp-20261209-171202_artifacts/phase355_native_capture.npz" \
  --out "$p/phase362-reduced-mean-pullback-new.json"
```

[CPU readback](phase362_reduced_mean_pullback_readback.json)
