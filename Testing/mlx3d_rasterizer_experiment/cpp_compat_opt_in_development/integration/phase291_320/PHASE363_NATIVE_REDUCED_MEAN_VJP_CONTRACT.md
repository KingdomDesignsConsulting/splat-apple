# Isolated native reduced world-mean pullback

This one-worker diagnostic implements the Phase 362 CPU formula in an additive private Metal kernel. It reads the authenticated Phase 355 float32 projected cotangents and recorded world-mean gradients for both routes and both cotangents. No training or render invocation, optimizer step, geometry publication, image load or shipped backend change is part of this probe. Forward, tile membership and active raster branches enter only through the retained arrays.

Use the Phase 362 positive normalized-determinant, near-plane-depth and unfloored eligibility gate. In each of four 4,096-row capture cases, Phase 362 selects only row 4056. Unselected rows return the existing stored three-component world mean bit for bit. The independent four-row control specifically covers ordinary depth, well-conditioned near depth, rotated near-plane anisotropy, and the same anisotropy forced to use the existing determinant-floor fallback. The folded, clamped negative must return its supplied fallback bits, including negative zero. The same-native-projected-cotangent independent float64 world pullback must pass 8e−6 absolute plus 3e−4 relative for each selected component. Reopen the native output and compare all selected rows.

The full fixed-native-forward raster-plus-world reference and the fully float64 projection reference remain separate product diagnostics. Record their ratios and signed losses without changing the stage-local verdict. P362's CPU deterministic signed product narrowly missed against the fixed-native-forward reference. Matching the stage tolerance does not advance a default or reopen Phase 349.

One row runs per thread with 64 threads per group and no global scratch allocation inside the kernel. The largest dispatch supplies 393,216 input row bytes plus a 20-float camera and one integer, and returns 65,536 output bytes. Ineligible lanes copy three components and the selection flag. Device allocations stay below the 13 GiB live-plus-cache guard and 6 GiB cache limit. Record active, cached and peak allocations alongside the original free-memory and thermal gates, using the existing 15% two-sample shared GPU admission contract. At most one worker and no concurrent native processes.

For each input, record first synchronized kernel evaluation separately from five warmed evaluations on fixed operands. Strictly require byte-exact repetition. These times reflect a microbenchmark of the isolated pullback, and the first case can include compilation. No inference about training-loop throughput, corrected publication or cross-process recovery follows from these timings.

From the selected source checkout using the pinned interpreter:

```sh
d=Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration
p="$PWD/results/phase291-320"
export PHASE363_CAPTURE="$p/phase355-conditioned-vjp-20261209-171202_artifacts/phase355_native_capture.npz"
python "$d/run_phase363_reduced_mean_vjp.py" --cpu-preflight --out "$p/phase363-cpu-new.json"
python "$d/run_phase363_reduced_mean_vjp.py" --attest-m4 --out "$p/phase363-native-new.json"
```

[CPU dry run](phase363_cpu_preflight.json) · [CPU mathematical reference](PHASE362_REDUCED_MEAN_PULLBACK_CONTRACT.md)
