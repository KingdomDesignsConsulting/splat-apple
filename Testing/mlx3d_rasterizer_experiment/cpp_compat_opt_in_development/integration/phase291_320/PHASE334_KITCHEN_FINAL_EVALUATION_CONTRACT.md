# Kitchen final-view qualification at 600 steps and matched time

The Phase 331 development screen selected the Phase 321 deterministic backward with constrained shuffle. It passed all five gates for each of the three registered contrasts. The sealed Kitchen comparison uses all 12 final views and all three seeds, with original backward in filename order as control. Both arms share a train-only map of 255 Kitchen views, the original raster convention, the 256 × 192 renderer and the fixed training calibration. Use Phase 333's independently reviewed pose receipt after every final view passes localization. This measures within-acquisition held-out view quality.

## Two frozen training cohorts

- **Fixed work.** Score the exact six original Phase 331 step-600 checkpoints. The 600-step scheduling and candidate nomination remain fixed.
- **Matched observed time.** Score the original and combined Phase 332 replay models at the latest archived observation no later than each seed's frozen deadline. The deadline is the earlier of the two original Phase 331 step-600 observation times for those same arms.
- The original Phase 331 observations would select steps 600/540, 540/600 and 600/540 across seeds 20402–20404. They establish the budget, while the replay's observed clock selects the actual saved checkpoint. The Phase 332 training clock includes lazy compilation during training and the periodic development scoring, and excludes measured snapshot capture and serialization overhead. The initial score is step zero after setup and forward compilation, with elapsed observation zero. Use its authenticated initial parameter bundle if no positive-step observation fits the budget.
- Scoring both cohorts on the same final poses separates the train-budget questions. Hash and compare repeated step-600 endpoints before freezing. Require the deterministic replay to reproduce its original state, development endpoint and continuation. Report numerical and metric variation for the original backward replay, whose previous behavior can vary despite repeatable setup. The selected checkpoint body must match the frozen data and measured observation receipt. A broken comparison stops before final localization.

The frozen selection records each inputset hash, source worker receipt, seed, arm, step, observed time, complete checkpoint hash and state hash. It binds the prior Room-style decision criteria and the Kitchen map freeze. Canonical JSON uses sorted keys, compact separators and one trailing newline. Publish its exact SHA-256 before the first final decode or localization.

## Final evaluation and gates

Correct the resized camera principal point to integer pixel centers with the training convention. Normalize final poses with the training-only center and radius for the seed. Use the same Lanczos RGB resize, black background, float32 renderer, per-view PSNR from RGB MSE with a 1e-10 floor and frozen SSIM as Phase 331. Record each view, then compute the arithmetic mean by seed and arm. Authenticated identical checkpoints across labels share a score. The final summary uses paired differences across the three seeds.

| Required gate | Threshold |
|---|---:|
| Fixed-work median paired PSNR difference | ≥ +0.30 dB |
| Fixed-work paired SSIM difference on every seed | ≥ −0.005 |
| Matched-time median paired PSNR difference | ≥ 0 dB |
| Matched-time paired SSIM difference on every seed | ≥ −0.005 |
| Median adjusted replay training elapsed ratio | ≤ 1.05 |

These are the already frozen Phase 331 combined work and timing thresholds. Apply the SSIM floor to both scoring cohorts. The Phase 332 elapsed gate remains a hard qualification criterion. A complete and authenticated replay may proceed to sealed scoring for quality evidence when it misses this gate. Freeze the elapsed limit, ratio and failed decision with the selected snapshots before any final-view access. The measured gate failure precludes promotion under this protocol. Use the first complete replay and its recorded budget observations. Require all six step-600 endpoints, all six archived matched-time states and all 12 accepted Phase 333 poses. A conclusion uses measured final scores for both cohorts. Step-600 scores and development observations cannot stand in for the measured time-budget comparison.

Use the existing exclusive GPU lease and two admission readings at or below 15% with a two-second separation, plus the unchanged memory and interaction guards. The per-seed scorer makes a durable exclusive reservation before its first full-resolution byte read. It records the resource admission for each view and flushes the complete per-label scores after rendering. Report a missing or interrupted score as incomplete. Do not reopen a consumed reservation for another selection.

## Frozen execution sequence

From the active checkout use the pinned Python environment. Make and verify the canonical selection without accessing final images. Publish the selected bytes and record their digest. Obtain and independently review the Phase 333 localization receipt under that exact selection hash. The private receipt, raw original/replay reports, inputset, and final directory are the only runtime input locations.

```sh
d=Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration
export KITCHEN_PHASE331_INPUTS KITCHEN_PHASE331_INPUTS_SHA256
export KITCHEN_PHASE331_REPORT KITCHEN_PHASE332_REPORT
python "$d/freeze_phase334_kitchen_scoring.py" \
  --phase331-report "$KITCHEN_PHASE331_REPORT" --phase332-report "$KITCHEN_PHASE332_REPORT" \
  --out "$KITCHEN_PHASE334_SELECTION"

export KITCHEN_PHASE334_SELECTION KITCHEN_PHASE334_SELECTION_SHA256
python "$d/run_phase334_kitchen_final.py" --verify-selection \
  --out results/phase291-320/phase334-selection-verification.json

export KITCHEN_PHASE329_MAP_RECEIPT
export KITCHEN_PHASE333_FINAL_RECEIPT KITCHEN_PHASE333_FINAL_RECEIPT_SHA256 KITCHEN_IMAGES_2
stamp=$(date +%Y%m%d-%H%M%S)
python "$d/run_phase334_kitchen_final.py" --attest-m4 \
  --out "results/phase291-320/phase334-kitchen-final-$stamp.json"
```
