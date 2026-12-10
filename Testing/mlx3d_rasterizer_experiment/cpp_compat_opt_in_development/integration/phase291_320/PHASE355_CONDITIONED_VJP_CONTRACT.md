# Phase 355 conditioned Gaussian gradient diagnosis

Phase 349 failed its original matched-route tolerance. This experiment examines only the retained seed-20402 step-600 checkpoint, camera 243, and row 4056 with stable ID 5051. It repeats one step outside the scheduled population edit on both original routes to identify the named field. It uses the exact authenticated training photo and camera, the same projected forward kernel and legacy tile list, and the original 8e−6 absolute plus 3e−4 relative tolerance. The result is numerical evidence only.

The independent float64 CPU projection places the row at camera depth 0.011800298 just beyond the 0.01 visibility cutoff. Its 2D covariance condition number is 86,551.37. The row projects outside the image at (15990.85, 6565.58), radius clamps to 1,000 pixels, and the bounded tile coordinates predict bottom-right tile 191. Validate actual native membership, float32 depth, covariance, rounded determinant and determinant-floor fallback. Record all five native parameter gradients under the actual training loss, plus the full image cotangent. For a separate signed test, use a fixed seed-355 uniform cotangent of ±0.125 supported only on tile 191. Capture the local projected gradients and direct deterministic shape gradients under both cotangents.

The CPU audit authenticates the source checkpoint, gradients and native plan. It evaluates the ordered tile in float64 with the recorded native projected values first, then uses independent float64 projection from the world parameters. Each calculation holds the tile list fixed and applies the alpha and transmittance thresholds to its own values. Report active-branch differences separately. Compare the two projected references against the actual native projected derivatives. Push the float64 derivatives through independent projection with 1e−6 and 5e−7 central steps, and report the refinement agreement before interpreting the comparison. The first calculation isolates raster arithmetic on the native projected inputs. The second describes the mathematical projection plus raster arithmetic for that fixed list. Neither reference treats threshold boundaries as smooth. The CPU tile-local gradient passed a separate two-layer signed test against central differences of the existing floating-point reference compositor, within 2e−8 plus 2e−6 relative across all projected derivative fields.

Use one M4 worker under the existing shared 15% admission ceiling, 20% free-memory floor, 6 GiB cache limit, 13 GiB live-plus-cache guard and two-million interaction cap. The diagnostic records no timing data. Report a reproduced or unreproduced witness without rerunning for agreement. The Phase 349 failure remains fixed and this phase produces no sorting or promotion decision. The private native capture stays outside GitHub.

Use the same Phase 331 and Phase 332 input environment as Phase 349, including `KITCHEN_PHASE329_TRAIN_IMAGES`. From the selected checkout:

```sh
d=Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration
python "$d/phase291_320/phase355_conditioned_inputs.py"
python "$d/run_phase355_conditioned_vjp.py" --cpu-preflight --out "$CPU_PREFLIGHT"
python "$d/run_phase355_conditioned_vjp.py" --attest-m4 --out "$RAW_REPORT"
python "$d/phase291_320/audit_phase355_conditioned_vjp.py" --report "$RAW_REPORT" --out "$AUDIT_REPORT"
```
