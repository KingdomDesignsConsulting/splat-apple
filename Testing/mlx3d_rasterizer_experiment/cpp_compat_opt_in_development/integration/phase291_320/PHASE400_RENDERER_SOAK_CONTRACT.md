# Phase 400 · Installed mixed-scene renderer soak

Hold the Phase 390 installed wheel and its dependencies fixed. From the already admitted Phase 394 results, authenticate both endpoints and these four case identities:

| Schedule | Phase 394 scene and case | Training camera | Raster | Interactions |
| ---: | --- | --- | --- | ---: |
| 1 | Kitchen case 0 | `train-0090` | 640×480 | 647,594 |
| 2 | Room case 0 | `train-0138` | 384×256 | 147,598 |
| 3 | Kitchen case 3 | `train-0049` | 1024×768 | 1,628,067 |
| 4 | Room case 3 | `train-0168` | 960×640 | 218,079 |

Run all four cases in one isolated installed consumer and alternate the scenes each frame. Cache only the authenticated CPU parameters of the two checkpoints, with the existing public corrected preview implementation constructing/rendering each camera. Cycle the complete schedule 256 times for 1,024 frames. Require each frame's float32 RGB, decoded RGB and interaction count to match Phase 394. Publish one PNG per case and independently verify its decoded hash and exact file bytes against Phase 394. Keep private inputs and outputs on the approved host. Read no source photos, packed RGB targets, development or final images.

Keep the existing shared single-worker GPU lease, 15% admission ceiling, memory and thermal checks, 6 GiB cache setting, 13 GiB live-plus-cache bound and two-million interaction cap. Observe memory at every completed render and both loop boundaries. Report per-case warm p50/p95 and sampled memory for cycle 0 and cycles 1–63, 64–127, 128–191 and 192–255. Report effective wall time and any observed memory or timing growth. Rendering times exclude PNG publication and audit hashing. Qualification requires exactness and bounded resources within this workload and observed elapsed time. No camera size, population, quality or hardware boundary changes.

## Reproduction

From `Phases/active` with the pinned Python 3.13 environment:

```sh
d=Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration
p="$PWD/results/phase291-320"
run_id="$(date -u +%Y%m%d-%H%M%S)"
umask 077
python "$d/run_phase400_renderer_soak.py" --cpu-preflight --out "$p/phase400-renderer-soak-preflight-$run_id.json"
python "$d/run_phase400_renderer_soak.py" --attest-m4 --out "$p/phase400-renderer-soak-native-$run_id.json"
```

Use `PHASE400_RESULTS` for a relocated private artifact root and `PHASE390_WHEEL` for a relocated wheel with the same verified bytes. [Phase 394 coverage](PHASE394_RENDERER_COVERAGE_RESULTS.md) · [Phase 390 wheel](PHASE390_INSTALLED_COMPACT_LOSS_RESULTS.md)
