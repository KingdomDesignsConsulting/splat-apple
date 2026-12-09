# Phase 331 Kitchen development screen

The 9 fresh workers trained for 600 steps. Independent readback authenticated 50 source hashes and 171 stored tensors. All nine arms passed the continuation contract. Each of the six derivative arms had zero recorded state differences. The 12 final views remain sealed.

| Contrast | Median endpoint ΔPSNR | Minimum endpoint ΔSSIM | Median elapsed ratio | Median equal-time ΔPSNR |
|---|---:|---:|---:|---:|
| derivative-filename minus original-filename | +0.1495 dB | +0.00145 | 1.0089 | +0.2679 dB |
| derivative-shuffle minus derivative-filename | +4.2605 dB | +0.07707 | 0.9816 | +4.0682 dB |
| derivative-shuffle minus original-filename | +4.4291 dB | +0.07853 | 1.0096 | +4.4992 dB |

| Seed | Contrast | Common observed time | Control step | Treatment step | Equal-time ΔPSNR |
|---:|---|---:|---:|---:|---:|
| 20402 | derivative | 11.665 s | 600 | 540 | +0.6326 dB |
| 20403 | derivative | 12.573 s | 600 | 540 | +0.1019 dB |
| 20404 | derivative | 12.108 s | 600 | 540 | +0.2679 dB |
| 20402 | shuffle | 11.955 s | 540 | 600 | +3.8241 dB |
| 20403 | shuffle | 12.131 s | 540 | 600 | +4.0682 dB |
| 20404 | shuffle | 12.215 s | 600 | 540 | +4.3497 dB |
| 20402 | combined | 11.665 s | 600 | 540 | +4.5121 dB |
| 20403 | combined | 12.131 s | 540 | 600 | +3.7866 dB |
| 20404 | combined | 12.108 s | 600 | 540 | +4.4992 dB |

| Seed | Arm | First observed 14 dB | First observed 16 dB | First observed SSIM 0.40 | Recovery |
|---:|---|---:|---:|---:|---|
| 20402 | original-filename | 9.37 s (step 480) | Unmet | Unmet | Pass |
| 20402 | derivative-filename | 9.75 s (step 480) | Unmet | Unmet | Pass |
| 20402 | derivative-shuffle | 2.43 s (step 120) | 4.90 s (step 240) | 4.90 s (step 240) | Pass |
| 20403 | derivative-filename | 9.82 s (step 480) | Unmet | Unmet | Pass |
| 20403 | derivative-shuffle | 1.19 s (step 60) | 4.93 s (step 240) | 3.77 s (step 180) | Pass |
| 20403 | original-filename | 3.79 s (step 180) | Unmet | Unmet | Pass |
| 20404 | derivative-shuffle | 2.45 s (step 120) | 4.86 s (step 240) | 3.61 s (step 180) | Pass |
| 20404 | original-filename | 7.14 s (step 360) | Unmet | Unmet | Pass |
| 20404 | derivative-filename | Unmet | Unmet | Unmet | Pass |

The combined candidate passed nomination for separate final-view qualification.

Supervisor receipt SHA-256 7f9f5e1b8b82894a7b7d352fbc6f4c653fc196406f03ddd058976af216d738df.

The study reused the Phase 327 criterion without changing the thresholds on Kitchen. Each shuffled run first observed 16 dB at step 240. All filename-order runs stayed below 16 dB over the measured 60-step evaluation cadence. The equal-time table makes that discrete sampling explicit. [Preregistered Kitchen contract](PHASE331_KITCHEN_THREE_ARM_CONTRACT.md)

All resource samples stayed within the approved limits. Peak admitted GPU utilization was 23%, minimum sampled free memory was 55%, and peak sampled allocator live plus cache was 3,515.44 MiB. [Independent physical readback](phase331_kitchen_three_arm_readback.json) · [Input preparation readback](phase331_kitchen_preflight_readback.json)

Recompute the CPU audit from the active checkout with the original private supervisor receipt and inputset retained locally:

```sh
d=Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration
r=results/phase291-320
PYTHONPATH=. python "$d/phase291_320/audit_phase331_kitchen_three_arm.py" \
  "$r/phase331-kitchen-three-arm-20261209-131249.json" \
  --inputs "$r/phase331-kitchen-inputs-20261209-131213"
```
