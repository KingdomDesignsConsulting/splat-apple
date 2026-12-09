# Phase 295 physical control and Phase 296 decision

Three fresh guarded M4 workers finished 600 steps on the training-only Bonsai map. All used 4,096 initial Gaussians, 255 training cameras, 15 development cameras, 256×192 targets, SH0 and the frozen objective. The 22 reserved final views remain sealed. The runnable control and its evaluation protocol are frozen at ed5f52e2e1feb6d03578fb49c38a5686f3cf943e. See the independent audit for source, receipt and checkpoint identities.

| Seed | Initial PSNR | Final PSNR | Final SSIM | Elapsed seconds | First observed 14 dB |
|---:|---:|---:|---:|---:|---:|
| 20402 | 11.6960 | 14.3630 | 0.36156 | 9.4632 | step 600 |
| 20403 | 11.6596 | 14.7219 | 0.37030 | 9.3078 | step 300 |
| 20404 | 11.3954 | 14.7312 | 0.37989 | 9.1791 | step 420 |

No sampled point attained 16 dB. Seed 20404 reached 0.40565 SSIM at step 540 and fell below 0.40 at the endpoint. Each run recorded five transactions with 128 additions net of split-parent retirement and 128 prunes apiece. All ended with 4,096 live Gaussians. Maximum admitted GPU utilization was 22%, minimum admitted free system memory was 68%, and maximum sampled training-step MLX peak was 204.42 MiB. All three passed exact checkpoint restoration, identical next rendered RGB and the frozen step-601 parameter/moment tolerances. The largest observed continuation state difference was 3.37e-6. The earlier Phase 287 quaternion excursion is still open. These reduced-resolution scores use a new map, split, initialization and projection convention. They do not isolate an improvement versus Phase 287.

## Five-phase review and bounded comparison

Adjacent training cameras had median axis separation 3.64 degrees. For every seed and every 60-step interval, the five development cameras closest in angle to the recent training views gained more PSNR than the five farthest. The median near-minus-far difference was 2.79 dB. These 30 intervals reuse scenes, cameras and trajectories. They are descriptive observations and do not establish causation or 30 independent replicates. Pose order, population edits, and training time can all affect the result. See camera_order_geometry.json for the analysis definition and per-window values.

Priorities after this review are (1) test temporal camera order, (2) replay the original Phase 287 checkpoint before expanding recovery scope, (3) test scale initialization if the ordering result leaves a quality limitation. A schedule-only paired comparison directly addresses the measured concentration of pose angles without changing the renderer, objective, population policy, map, camera parameters or initialization.

Phase 296 pairs a fresh filename-order control with one fixed, seeded permutation for each matched seed. Shuffle the first 90 training positions and the last 164 separately; leave position 90 (zero-based) fixed. Repeat the resulting 255-view cycle. This matches per-camera exposure through step 600 and the continuation camera at step 601. Intermediate exposure intentionally differs. Compare development metrics every 60 steps. No result is inferred from the simulated angle distributions. Both arms are fresh to reduce machine/session timing confounds. Alternate within-pair execution order between seeds.

Predeclared screen across three pairs: median endpoint gain at least 0.30 dB, every endpoint SSIM delta at least -0.005, median training elapsed ratio at most 1.05, median equal-time PSNR delta at least zero. For equal time, use the smaller of the two final observed evaluation times and the latest available sample at or before that budget for each arm. Include the initial sample at zero. This discrete measure can compare different sampled steps. Report it alongside the endpoints and curves. Record counterexamples and all gates independently. A complete matrix and passing resource, recovery and numerical contracts are prerequisites. A successful training matrix by itself does not qualify a schedule change. Keep the filename-order control selected pending independent review. Historical Phase 295 receipts remain distinct from the six new physical slots.

## Reproduction

Run from the active checkout at the experiment commit, with the same two absolute BONSAI_IMAGES_2 and TRAIN_ONLY_SPARSE paths used by Phase 295. With the documented layout they point to the shared Bonsai images_2 and the audited dec04_dataset_v2/sparse/0 directory. All physical execution goes through the inherited supervisor. If a worker fails, retain its original report, log, endpoint and private checkpoint. Choose a fresh output for every retry.

```zsh
d=Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration
p="$d/phase291_320"
conda run -n splat_apple python "$p/phase295_review/audit_phase295.py" --report results/phase291-320/phase295-20261208-215834.json --integration "$d" --bundles-root results/phase291-320/prepared-inputs
conda run -n splat_apple python "$p/phase295_review/audit_camera_order.py" "$p/bonsai_protocol.json" results/phase291-320/phase295-20261208-215834_artifacts
conda run -n splat_apple python "$p/test_phase296_schedule.py"
out="results/phase291-320/phase296-$(date +%Y%m%d-%H%M%S).json"
conda run --no-capture-output -n splat_apple python "$d/run_phase296_camera_order.py" --attest-m4 --out "$out" &&
conda run -n splat_apple python "$d/analyze_phase296_pairs.py" "$out"
```
