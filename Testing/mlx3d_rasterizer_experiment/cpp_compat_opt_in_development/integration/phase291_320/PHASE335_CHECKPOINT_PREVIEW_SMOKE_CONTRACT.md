# Checkpoint preview compatibility on Kitchen

Run the public checkpoint preview CLI on two existing Phase 331 checkpoint bodies for seed 20402, original filename order and deterministic derivative with constrained shuffle. Use zero-based training camera index 90 from the authenticated prepared camera bundle. Both checkpoints use the same normalized world-to-camera matrix, raster intrinsics and 256 × 192 resolution. This test reads zero training, development or final image files.

Authenticate each checkpoint's origin worker, file digest, stored parameter state, camera bundle and protocol before rendering. Invoke the public CLI with the canonical camera descriptor and SHA-256. Compare its exact raw C-order float32 RGB digest to a fresh render using the frozen bounded tile renderer on the same loaded checkpoint. Require every decoded PNG byte to match the frozen frame quantized by clipping to [0, 1], multiplying by 255 and casting to uint8. Check the public receipt's input and output hashes, dimensions, training role, step, population and interaction bounds. Run both payloads serially under separate isolated workers and the shared 15% GPU admission gate. Save private PNGs and source-safe checksums.

From the active checkout export the original Phase 331 run and prepared inputs using their published hashes. The first command validates inputs without accessing GPU. The second uses the guarded physical supervisor.

```sh
d=Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration
export KITCHEN_PHASE331_INPUTS KITCHEN_PHASE331_INPUTS_SHA256 KITCHEN_PHASE331_REPORT
python "$d/run_phase335_checkpoint_preview_smoke.py" --cpu-preflight --out /tmp/splat-phase335-preview-preflight
python "$d/run_phase335_checkpoint_preview_smoke.py" --attest-m4 \
  --out "results/phase291-320/phase335-checkpoint-preview-$(date +%Y%m%d-%H%M%S).json"
```
