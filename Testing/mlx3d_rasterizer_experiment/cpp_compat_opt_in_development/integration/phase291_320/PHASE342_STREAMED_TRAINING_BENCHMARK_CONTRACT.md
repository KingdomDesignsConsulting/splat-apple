# Streamed prepared training at 640 × 480

Use the authenticated Phase 341 Kitchen fixture for seed 20402. It stores all 255 frozen training views, the exact Phase 331 constrained-shuffle order and 4,096 initial SH0 Gaussians. The prepared targets comprise 235,008,000 RGB8 bytes in 16 shards. Public CPU validation authenticates all targets before admission. Each physical CLI authenticates the RGB it consumes. The benchmark opens no source dataset images and uses no development or final views.

Run four separately admitted processes using the verified Phase 337 protocol. Train uninterrupted to step 121. Independently train to step 119, authenticate the prior worker and its checkpoint, and resume for two updates in a fresh process. Require the same 121 exposures and a nonempty identical population transaction at step 120. Compare the completed step-121 checkpoint byte for byte and verify all 19 tensors. Launch the public preview in a separate process from the resumed checkpoint. Verify its raw float32 hash against both training receipts and authenticate the 640 × 480 PNG.

Collect each process wall time and maximum resident bytes, the three trainer loop times and the final training loss. Compute PSNR and mean absolute error of the decoded PNG against the authenticated training target for camera 90. These are training-view diagnostics for this benchmark. The native interaction, memory and depth-key guards retain their production limits.

Use the shared 15% GPU admission threshold and the existing exclusive lease and cooldowns. From the active checkout export the Phase 331 evidence paths and the verified Phase 341 descriptor and storage directory through the fixture receipt path.

```sh
d=Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration
export KITCHEN_PHASE331_INPUTS KITCHEN_PHASE331_INPUTS_SHA256 KITCHEN_PHASE331_REPORT
export KITCHEN_PHASE341_PREPARED KITCHEN_PHASE341_PREPARED_SHA256
python "$d/run_phase342_streamed_training_benchmark.py" --cpu-preflight \
  --out "results/phase291-320/phase342-preflight-$(date +%Y%m%d-%H%M%S).json"
python "$d/run_phase342_streamed_training_benchmark.py" --attest-m4 \
  --out "results/phase291-320/phase342-streamed-benchmark-$(date +%Y%m%d-%H%M%S).json"
```
