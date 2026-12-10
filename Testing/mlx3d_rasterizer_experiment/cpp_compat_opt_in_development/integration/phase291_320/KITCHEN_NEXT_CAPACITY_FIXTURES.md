# Kitchen capacity fixtures for Phases 346 and 347

Phase 346 varies raster size while keeping the same 4,096-point initialization and the same 255-view training sampler. Phase 347 varies the starting population while keeping the exact 336×252 target bytes and the existing population policy. Both use seed 20402 and the authenticated training-only map. The comparisons use separate fixtures so a change in raster and a change in initialization do not occur in the same trial. [CPU capacity sweep](kitchen_initial_capacity_sweep_readback.json)

| Fixture | Raster | Starting population | Max CPU tile interactions | Max with 1 px padding |
|---|---:|---:|---:|---:|
| Phase 346, packed RGB stream | 704×528 | 4,096 | 1,558,621 | 1,572,419 |
| Phase 347, version 1 NPZ | 336×252 | 6,144 | 592,220 | 603,253 |

The CPU projection covers all 255 initial-state cameras, including the two-million interaction cap and the packed depth-key bound. Training and preview retain their runtime checks as the state changes. Neither fixture uses development or final pixels.

Phase 346 keeps the full source rectangle and 4:3 raster. It applies the original RGB LANCZOS resampler to the verified source bytes, scales the original calibrated intrinsics, and translates the principal point to integer pixel centers once. The expected payload is 284,359,680 RGB bytes in 16 shards with fifteen full shards of 17,842,176 bytes. Phase 347 preserves all 4,096 original parameter rows and appends 2,048 distinct train-visible points drawn from the remaining real observations with seed 20402. Positions and colors come from the training-only map and use the original SH0 initializer. The starting count equals the existing 6,144 population limit. [Phase 341 fixture](phase341_streamed_fixture_readback.json) · [Phase 338 fixture](phase338_prepared_fixture_readback.json)

Use the existing Phase 331 provenance environment (`KITCHEN_PHASE331_REPORT`, `KITCHEN_PHASE331_INPUTS`, `KITCHEN_PHASE331_INPUTS_SHA256`) and `KITCHEN_PHASE329_TRAIN_IMAGES`. The producer requires the exact private parent receipts and creates new local directories. It runs the appropriate CPU validator before writing each completion receipt.

```sh
d=Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration
python "$d/prepare_phase346_347_kitchen_capacity.py" \
  --phase 346 --phase341 "$PHASE341_FIXTURE" --out "$NEW_PHASE346_FIXTURE"

python "$d/prepare_phase346_347_kitchen_capacity.py" \
  --phase 347 --phase341 "$PHASE341_FIXTURE" --phase338 "$PHASE338_FIXTURE" \
  --out "$NEW_PHASE347_FIXTURE"
```
