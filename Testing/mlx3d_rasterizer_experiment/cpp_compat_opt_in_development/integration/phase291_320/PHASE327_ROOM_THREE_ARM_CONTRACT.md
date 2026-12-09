# Phase 327 Room three-arm development screen

This is a prospective study of the Phase 321 derivative and Phase 324 constrained shuffle on a second scene. Train from fresh SH0 initializations using the independent Phase 325 Room split and positively identified Phase 326 reconstruction and development-localization receipts. The 255 training views supply all map geometry and 4,096-landmark initializations. Use 15 development views with poses localized against the fixed map. Keep the 41 final views sealed. Match the Phase 295 center/radius and pixel-center calibration convention, optimizer, original population policy with a 6,144 cap, 256 × 192 output, development metric definitions, and 60-step scoring interval through step 600.

Each of seeds 20402, 20403 and 20404 runs original backward with filename order, deterministic backward with filename order, and deterministic backward with constrained shuffle. Rotate their order in a three-position Latin square so each arm appears once in each position. Reuse the Phase 296 training and evaluation loop and the verified initial bundle. Workers bind the selected protocol and trainer inside isolated processes. Both filename arms have the same itinerary and the shuffled arm uses Phase 296's two exposure strata with the first continuation view fixed. Compare identical checkpoint codec, exact initial live-to-restored state, exact next RGB, exact integer state and the established floating state tolerances rtol 3e-4 and atol 8e-6 at step 601. A complete trajectory from an original arm with a failed continuation stays a descriptive comparator. The two candidate arms must each pass continuation on every seed.

## Predeclared contrasts

All nine workloads must finish training and preserve their complete identity, sampler, view-level development curves and resource evidence. The comparison tells us which effects are caused by the backward change alone, the schedule change on the derivative, and their combined candidate.

| Treatment minus control | Median endpoint ΔPSNR | Each endpoint ΔSSIM | Median elapsed ratio cap | Median equal-time ΔPSNR |
|---|---:|---:|---:|---:|
| Derivative filename minus original filename | ≥ −0.30 dB | ≥ −0.005 | ≤ 1.15 | ≥ −0.30 dB |
| Derivative shuffle minus derivative filename | ≥ +0.30 dB | ≥ −0.005 | ≤ 1.05 | ≥ 0 dB |
| Derivative shuffle minus original filename | ≥ +0.30 dB | ≥ −0.005 | ≤ 1.05 | ≥ 0 dB |

The 0.30 dB and 0.005 values follow Phase 324's quality discrimination and SSIM bound. The derivative-only test permits a 15% training-time overhead because Phase 323 measured up to 12.2% median-step overhead in the three scheduled-edit trials, while the combined treatment must recover the original selected path's time budget within the original 5% screen. This threshold distinguishes a recovery improvement from a quality/performance promotion decision. Compare each seed at the lesser of the two step-600 observation times. Use the latest sample at or before that time, with the initial score at zero. Report both selected sample steps and first observed threshold crossings. Elapsed time includes ordinary compilation and development evaluation but excludes input preparation.

Passage nominates the combined candidate for the separately authorized frozen final-view protocol. Adoption of a new default requires the later final comparison, recovery across scheduled population changes, and evidence for the intended deployment scope. A failed screen leaves the selected filename-order control as the reference and retains all nine measured outcomes. Phase 322 is an independent planner change and is outside this comparison.

## Prepare and dispatch

The independent map reviewer supplies the two Phase 326 SHA-256s before Room preparation. Use the pinned Python environment. Both image and inputset roots are private host paths. The assembler verifies all map and input identities before emitting its receipt, and never opens final views.

```sh
d=Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration
python "$d/prepare_phase327_room_inputs.py" \
  --map-run "$ROOM_PHASE326_RUN" --images "$ROOM_IMAGES_2" \
  --map-receipt-sha256 "$ROOM_MAP_RECEIPT_SHA256" \
  --development-receipt-sha256 "$ROOM_DEV_RECEIPT_SHA256" \
  --out "$ROOM_PHASE327_INPUTS"

# Set ROOM_PHASE327_INPUTS_SHA256 to the independently checked receipt digest.
export ROOM_IMAGES_2 ROOM_PHASE327_INPUTS ROOM_PHASE327_INPUTS_SHA256
stamp=$(date +%Y%m%d-%H%M%S)
python "$d/run_phase327_room_three_arm.py" --cpu-preflight \
  --out "results/phase291-320/phase327-room-preflight-$stamp.json"
python "$d/run_phase327_room_three_arm.py" --attest-m4 \
  --out "results/phase291-320/phase327-room-three-arm-$stamp.json"
```
