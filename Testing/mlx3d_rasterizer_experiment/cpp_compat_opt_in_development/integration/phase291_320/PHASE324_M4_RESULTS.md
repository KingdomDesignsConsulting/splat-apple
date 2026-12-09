# Phase 324 camera-order screen on M4

The constrained shuffle passed all five predeclared gates on the Phase 321 deterministic trainer. All six fresh workers completed 600 training steps and passed the live-to-restored step-601 comparison. Every recorded state delta was zero. The independent readback verified 53 source hashes and 114 checkpoint tensors. [Receipt audit](phase324_independent_schedule_readback.json)

| Seed | Endpoint ΔPSNR | Endpoint ΔSSIM | Shuffle / filename elapsed | Equal-time ΔPSNR |
|---|---:|---:|---:|---:|
| 20402 | +1.842080 dB | +0.071311 | 0.96394 | +0.898688 dB |
| 20403 | −0.108983 dB | +0.024556 | 0.92349 | +0.531321 dB |
| 20404 | +0.447279 dB | +0.037259 | 0.97562 | +0.326528 dB |

The median endpoint improvement was **0.447279 dB**, above the 0.30 dB gate. The minimum SSIM difference was +0.024556, and the median elapsed ratio of 0.96394 passed the 1.05 ceiling. At each pair's common time budget, the latest available filename-order observation was at step 540 and the shuffled observation was at step 600. The median equal-time improvement was **0.531321 dB**. Elapsed time includes periodic development scoring and ordinary training JIT, and excludes fixture preparation. [Frozen comparison contract](PHASE324_CANDIDATE_CAMERA_ORDER_CONTRACT.md)

All three shuffled seeds first reached 14 dB at step 180, in 3.35–3.56 seconds. Filename-order first reached it at steps 420, 420 and 300, respectively, in 5.60–8.41 seconds. The shuffled trajectories first reached 16 dB at steps 480, 480 and 540. None of the filename-order samples met 16 dB. These are first observed crossings at 60-step sampling resolution. The shuffled 20403 endpoint was 0.109 dB below its matched control despite reaching both targets earlier.

The six runs used 4,096 starting Gaussians, 256 × 192 images, equal per-view exposure, and the 15-view development set. Peak admitted GPU utilization was 33%, minimum sampled system free memory was 60%, and peak sampled allocator live plus cache was 1,338.09 MiB. This qualifies the constrained shuffle on this development screen. A new evaluation cohort and longer continuation are separate qualification work.

The M4 raw supervisor report is `phase324-camera-order-20261209-111448.json`, with SHA-256 `0795acebbfe0876918e350e6c24efc786a7ce96d5aa49822989599812921e627`. The worker reports, checkpoint files and logs remain on the host. Recompute the public audit from the active checkout using the pinned Python environment:

```sh
d=Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration
PYTHONPATH=. python "$d/phase291_320/audit_phase324_independent_schedule.py" \
  results/phase291-320/phase324-camera-order-20261209-111448.json
```
