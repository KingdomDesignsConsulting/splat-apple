# Prepared training at 336 × 252 through the second edit

Use the exact seed-20402 Kitchen train-only reconstruction, the 4,096 initial Gaussian parameters, all 255 prepared training views and the Phase 331 constrained-shuffle order. Resize to 336 × 252, keeping the previous 4:3 field of view. Recompute integer-center raster intrinsics from the frozen train calibration. The private bundle fits the 64 MiB public v1 limit. Use no development, final or legacy geometry.

Four separately admitted fresh CLI processes repeat the verified Phase 337 workflow. Train uninterrupted through step 241. Independently train to step 239, then authenticate its checkpoint and resume for two updates in a new process. Require identical ordered exposures and both nonempty population edits at steps 120 and 240. Compare the complete step-241 checkpoint and all 19 tensors, including optimizer and population state. Render the resumed checkpoint with the public preview at training camera 90. Require the full float32 RGB hash to agree with both trained endpoints and verify the linked public PNG and its decoded dimensions.

Each process uses the inherited exclusive GPU lease, the 15% admission ceiling and the existing cooldown. Report per-process wall time and peak resident bytes. Record training loop time and final training loss for all three trainer calls. The one-frame PSNR and mean absolute error are computed from the decoded public uint8 RGB against the corresponding prepared training target. These diagnostics describe the view used for the compatibility test.

With the verified fixture, Phase 331, and private receipt bindings exported, run CPU validation and then the guarded M4 campaign from the active checkout.

```sh
d=Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration
export KITCHEN_PHASE331_INPUTS KITCHEN_PHASE331_INPUTS_SHA256 KITCHEN_PHASE331_REPORT
export KITCHEN_PHASE338_PREPARED KITCHEN_PHASE338_PREPARED_SHA256
python "$d/run_phase338_prepared_resolution_capacity.py" --cpu-preflight \
  --out "results/phase291-320/phase338-preflight-$(date +%Y%m%d-%H%M%S).json"
python "$d/run_phase338_prepared_resolution_capacity.py" --attest-m4 \
  --out "results/phase291-320/phase338-prepared-capacity-$(date +%Y%m%d-%H%M%S).json"
```
