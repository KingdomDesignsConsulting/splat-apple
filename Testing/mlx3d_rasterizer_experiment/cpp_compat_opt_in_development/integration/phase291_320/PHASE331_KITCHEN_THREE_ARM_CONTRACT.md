# Phase 331 Kitchen three-arm development screen

Kitchen is the independent fallback cohort after the Room map failed its frozen provenance gates. Use the Phase 328 split with 255 training, 12 development, and 12 final views. Before training, require positively audited Phase 329 train-only map and Phase 330 fixed-map development localization receipts. They must agree on the 255 registered training names, source geometry hashes and applied calibration. All 12 development poses must be accepted. A failed provenance gate blocks the training run. The 12 final views remain sealed.

Run the exact Phase 327 three-arm method with Kitchen inputs and all 12 development views. For each of seeds 20402, 20403 and 20404, compare original filename-order backward, Phase 321 deterministic filename-order backward, and Phase 321 deterministic constrained shuffle. The same Latin square counterbalances arm order. Retain the 4,096-point initialization, 256 × 192 RGB, original activation and loss, 6,144 population cap, 120-step edit interval, 600 updates, 60-step development samples and same step-601 comparison. The 255-view denominator preserves the original shuffle strata and equal exposure. Use the original tile planner. The derivative and schedule remain distinct treatments. [Phase 327 method](PHASE327_ROOM_THREE_ARM_CONTRACT.md)

| Treatment minus control | Median endpoint ΔPSNR | Each endpoint ΔSSIM | Median elapsed cap | Median equal-time ΔPSNR |
|---|---:|---:|---:|---:|
| Derivative filename minus original filename | ≥ −0.30 dB | ≥ −0.005 | ≤ 1.15 | ≥ −0.30 dB |
| Derivative shuffle minus derivative filename | ≥ +0.30 dB | ≥ −0.005 | ≤ 1.05 | ≥ 0 dB |
| Derivative shuffle minus original filename | ≥ +0.30 dB | ≥ −0.005 | ≤ 1.05 | ≥ 0 dB |

Require exact starting restore state and next RGB, exact integer continuation state and float tolerances rtol 3e-4 and atol 8e-6. Both derivative arms on all three seeds are required to pass. A complete original trajectory with a failed continuation remains a descriptive comparator. For each pair, take the lesser of its latest observed step-600 times. Compare the latest available sample from each arm by that budget, including the initial metric at time zero. Report both selected sample steps, each gate, and first observed threshold crossings. Nomination requires all three contrasts to pass and authorizes only a separately frozen final-view qualification.

## Preparation and guarded dispatch

Select new private output paths and use the pinned environment from the active checkout. Enter the original Kitchen images directory and both reviewed Phase 329 and 330 receipts. The assembler reads training and development files only. The preflight reruns raw target digest checks and verifies the complete nine-worker manifest before the physical supervisor can begin. The existing serial lease, admitted utilization and memory limits apply.

```sh
d=Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration
export KITCHEN_IMAGES_2 KITCHEN_PHASE331_INPUTS
python "$d/run_phase331_kitchen_three_arm.py" --prepare \
  --map-run "$KITCHEN_PHASE329_RUN" --development-receipt "$KITCHEN_PHASE330_RECEIPT" \
  --map-receipt-sha256 "$KITCHEN_MAP_RECEIPT_SHA256" \
  --development-receipt-sha256 "$KITCHEN_DEV_RECEIPT_SHA256" --out "$KITCHEN_PHASE331_INPUTS"

# Export KITCHEN_PHASE331_INPUTS_SHA256 from the independently verified inputset receipt.
stamp=$(date +%Y%m%d-%H%M%S)
python "$d/run_phase331_kitchen_three_arm.py" --cpu-preflight \
  --out "results/phase291-320/phase331-kitchen-preflight-$stamp.json"
python "$d/run_phase331_kitchen_three_arm.py" --attest-m4 \
  --out "results/phase291-320/phase331-kitchen-three-arm-$stamp.json"
```
