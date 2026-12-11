# Phase 394 · Bounded installed corrected renderer coverage

Use the authenticated Kitchen step-600 checkpoint from Phase 376 and the installed Room step-241 checkpoint from Phase 390. The latter remains exact to the Phase 380 endpoint. Use the reproducible Phase 390 private wheel and an isolated consumer process with no checkout imports. Keep the existing corrected preview renderer, float32 SH0 parameters and camera projection. This is a qualification of the existing preview route, separate from compaction or any renderer optimization.

## Fixtures and acceptance

| Scene | Training camera indices | Native raster | Enlarged raster | Enlarged nominal / two-pixel-padded CPU interaction estimate |
| --- | --- | --- | --- | --- |
| Kitchen | 90, 49 | 640×480 | 1024×768 | 1,575,969 / 1,604,114 for 90; 1,628,067 / 1,658,019 for 49 |
| Room | 138, 168 | 384×256 | 960×640 | 313,194 / 315,382 for 138; 218,079 / 220,180 for 168 |

Select the archived preview camera first, then the alternate from the frozen training geometry. Preserve field of view using the Phase 341 pixel-center convention. Scale focal lengths by the uniform raster ratio and principal-point coordinates by `(c + 0.5) × ratio − 0.5`. Preserve the normalized pose and authenticate every descriptor against the same prepared geometry and endpoint. CPU interaction counts use the independent Phase 297 projection in float64 and a padded diagnostic. The actual renderer still enforces its original two-million interaction cap. These are camera-resize preview tests. They do not qualify training or quality at either larger raster. Read no source photographs, packed RGB targets, development images or final images.

Run four workers in Kitchen source, Kitchen installed, Room source, Room installed order. Each source worker renders its four camera/raster combinations once. Each installed worker establishes four cold observations, then renders the same alternating schedule 32 more times in the same isolated process. Require exact corrected float RGB and decoded RGB for every repeat. Encode and compare the first PNG bytes for each case. The first native-sized view in each scene must also match the historical float RGB, PNG, decoded RGB and interaction digest values. Newly added views compare source and installed execution of the same renderer. They have CPU interaction diagnostics and no independent per-pixel reference.

Record cold render time, warm median and p95, exact interactions, and sampled live plus cache. A render sample measures the synchronized public preview implementation, excluding PNG write and the audit hashes. The four cases share one worker, so cold observations include process warm-up ordering. Keep the 6 GiB cache setting, 13 GiB live-plus-cache ceiling, existing interaction cap, 20% free-memory floor and physical M4 serial admission at 15%. The existing worker timeout bounds wall time. This screen requires numerical and resource parity and reports timing, with no latency-improvement claim. Keep generated preview images, descriptors and raw reports private.

## Reproduction

From `Phases/active` with the pinned Splat-Apple Python 3.13 environment:

```sh
d=Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration
p="$PWD/results/phase291-320"
run_id="$(date -u +%Y%m%d-%H%M%S)"
umask 077
python "$d/run_phase394_renderer_coverage.py" --cpu-preflight --out "$p/phase394-renderer-preflight-$run_id.json"
python "$d/run_phase394_renderer_coverage.py" --attest-m4 --out "$p/phase394-renderer-native-$run_id.json"
```

The script binds the original private archives and wheel by digest. For a relocated archive set, use `PHASE394_RESULTS`. For a relocated wheel, use `PHASE390_WHEEL`.
