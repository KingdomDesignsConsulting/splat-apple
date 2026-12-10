# Larger streamed raster and larger prepared population

Both experiments use seed 20402, all 255 authenticated Kitchen training views and the frozen Phase 331 replay order. The prepared inputs bind the train-only calibration and the independent initial projection sweep. Use the archived training API, source hashes and prepared storage versions. Each experiment runs a separate four-process campaign with the shared 15% GPU admission check and exclusive inherited lease.

| Phase | Prepared storage | Raster | Initial Gaussians | Uninterrupted | Saved prefix | Fresh resume |
|---|---|---:|---:|---:|---:|---:|
| 346 | Streamed v2 | 704 × 528 | 4,096 | 241 updates | 239 updates | 2 updates |
| 347 | Prepared v1 | 336 × 252 | 6,144 | 121 updates | 119 updates | 2 updates |

Phase 346 changes the raster while keeping the original 4,096 Gaussian parameters. Phase 347 appends 2,048 training-only reconstruction landmarks to the original 4,096 rows. It reuses the byte-identical 336 × 252 training targets. The fixture receipt fixes that nesting and the landmark identities before any physical execution.

The physical train and preview routes use the public literal CLI commands. Authenticate the saved prefix and reproduce its scheduled population transaction in the independent uninterrupted run. Require the resume to reproduce the final scheduled population edit, the same ordered exposures, the exact final checkpoint bytes and 19 checkpoint tensors, and the same float32 preview. Compare the external public preview against both training receipts and verify its PNG. These runs use no source dataset image files, development views or final views. The optional score compares one decoded preview to its prepared training target.

Record trainer wall and loop time, maximum resident memory per public process, and the preview's reported MLX active, cache and peak allocation. The trainer retains its existing per-step 13 GiB live-plus-cache bound and two-million-interaction cap. An initial projection check does not predict later resource demand. Preserve private logs and incomplete outputs when a runtime gate fails. Each experiment has its own outcome and can run under the same frozen settings if the other stops.

Export the Phase 331 evidence and the exact fixture path and SHA for the requested phase. Use the pinned Python environment from the active checkout.

```sh
d=Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration
export KITCHEN_PHASE331_INPUTS KITCHEN_PHASE331_INPUTS_SHA256 KITCHEN_PHASE331_REPORT
export KITCHEN_PHASE346_PREPARED KITCHEN_PHASE346_PREPARED_SHA256
export KITCHEN_PHASE347_PREPARED KITCHEN_PHASE347_PREPARED_SHA256
stage=346
python "$d/run_phase346_347_capacity_extensions.py" --stage "$stage" --cpu-preflight \
  --out "results/phase291-320/phase$stage-preflight-$(date +%Y%m%d-%H%M%S).json"
python "$d/run_phase346_347_capacity_extensions.py" --stage "$stage" --attest-m4 \
  --out "results/phase291-320/phase$stage-capacity-extension-$(date +%Y%m%d-%H%M%S).json"
```
