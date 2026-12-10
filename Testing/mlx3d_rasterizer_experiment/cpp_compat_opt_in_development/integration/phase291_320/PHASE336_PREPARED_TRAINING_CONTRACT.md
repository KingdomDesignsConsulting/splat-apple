# Prepared training and exact resume across a population edit

Use the frozen Kitchen train-only reconstruction and Phase 331 preparation for seed 20402. Bind the 4,096 initial SH0 Gaussian values, first 255 normalized training cameras, matching hashed staged training images and the exact Phase 331 deterministic-shuffle permutation. Resize RGB inputs to 256 × 192 with Lanczos. Read only files under the authenticated Phase 329 training stage. The private uncompressed trainer bundle contains 255 uint8 RGB training targets and no development or final targets.

Use the public prepared trainer to run 121 uninterrupted updates and a separate 119-update run, then authenticate and resume the latter for two more updates. Both paths must execute the real scheduled edit at step 120 and the same ordered training views. Require a nonempty, identical edit transaction and exact population, next ID and checkpoint bytes. Verify the native checkpoint header and all parameter, optimizer, lineage and observation tensors. Match the resumed receipt's parent hash to the delivered step-119 checkpoint. Exercise the public checkpoint preview on both final outputs using prepared training camera 90. Require identical float32 frame hashes, decoded RGB bytes and PNG hashes, with each preview tied to its originating training receipt.

The 15% shared GPU admission ceiling and inherited single-worker lease apply. Measure each call to the three training and two preview entry points with a wall clock. Report in-process allocator samples, maximum observed active plus cache bytes and minimum free memory. This is a workflow compatibility test on one seed. The first uninterrupted leg can include cold Metal compilation, so the recorded durations describe these invocations.

From the active checkout, use the pinned environment and verified paths. The prepared bundle and physical outputs are private.

```sh
d=Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration
export KITCHEN_PHASE331_INPUTS KITCHEN_PHASE331_INPUTS_SHA256 KITCHEN_PHASE331_REPORT
export KITCHEN_PHASE329_TRAIN_IMAGES
export KITCHEN_PHASE336_PREPARED="results/phase291-320/phase336-prepared-kitchen-$(date +%Y%m%d-%H%M%S)"
python "$d/run_phase336_prepared_training.py" --prepare --out "$KITCHEN_PHASE336_PREPARED"
export KITCHEN_PHASE336_PREPARED_SHA256="$(shasum -a 256 "$KITCHEN_PHASE336_PREPARED/receipt.json" | cut -d ' ' -f 1)"
python "$d/run_phase336_prepared_training.py" --cpu-preflight \
  --out "results/phase291-320/phase336-preflight-$(date +%Y%m%d-%H%M%S).json"
python "$d/run_phase336_prepared_training.py" --attest-m4 \
  --out "results/phase291-320/phase336-prepared-training-$(date +%Y%m%d-%H%M%S).json"
```
