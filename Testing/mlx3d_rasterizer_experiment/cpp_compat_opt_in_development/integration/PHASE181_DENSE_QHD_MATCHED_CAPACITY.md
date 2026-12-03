# Phase 181 dense QHD retry and allocator history

**Parity and admission passed.** The 2×2 factorial ran on both frozen original release `0063302` and Phase 155 `c9e7c1a` across four previously calibrated seeds. Each worker started independently, rendered the same five moderate QHD predecessors, and replaced the scene with 700,000 dense Gaussians. Fit starts with the recorded target sorted-slot capacity. Retry starts with the original inherited capacity, forces the native overflow path, and converges on the same target during the first frame. Clear drops only the worker's cached MLX allocations after replacement and before first rendering. The harness records the clear call separately. The release implementations remain unchanged.

Native radix4 dispatch traces confirmed the expected one versus two first-frame calls. All completed frames had equal exact active duplicate counts and 68.67–68.74M sorted slots within their block. The retry's first attempt was the deliberate exception at approximately 54.4M slots. All 168 bitwise completed-frame comparisons passed. Frame timings include synchronization. Warm differences pair like-index samples within the block, and the displayed range spans independent blocks.

## Measured effects

| Renderer and contrast | First paired Δ ms (range) | Warm paired Δ ms (range) | Warm positive blocks |
|---|---:|---:|---:|
| release/retry with cache | +424.703 (-2137.381 to +529.276) | -61.117 (-266.198 to -1.245) | 0/4 |
| release/retry without cache | +687.842 (+572.948 to +2055.980) | +76.857 (+20.513 to +229.480) | 4/4 |
| release/clear without retry | -57.960 (-2656.013 to +22.790) | -51.573 (-268.286 to -20.056) | 0/4 |
| release/clear with retry | +205.178 (+66.462 to +1537.349) | +68.823 (+5.583 to +236.459) | 4/4 |
| release/interaction | +263.138 (+43.672 to +4193.361) | +137.974 (+21.758 to +495.678) | 4/4 |
| phase155/retry with cache | +499.924 (+218.553 to +535.783) | +108.004 (-54.637 to +229.961) | 3/4 |
| phase155/retry without cache | +609.917 (+588.244 to +739.197) | +20.031 (-23.540 to +60.198) | 2/4 |
| phase155/clear without retry | +22.115 (-489.757 to +35.339) | +1.150 (-5.588 to +5.794) | 2/4 |
| phase155/clear with retry | +110.066 (-78.539 to +241.309) | -70.886 (-255.860 to +107.297) | 2/4 |
| phase155/interaction | +164.706 (+52.462 to +411.218) | -79.275 (-253.501 to +97.441) | 2/4 |
| phase155 vs release/fit keep | -68.106 (-2190.187 to +3.237) | -29.957 (-306.989 to +3.738) | 1/4 |
| phase155 vs release/retry keep | +13.816 (-3.660 to +165.747) | +109.436 (+6.821 to +252.994) | 4/4 |
| phase155 vs release/fit clear | +1.823 (-23.931 to +36.077) | +10.151 (+1.908 to +62.836) | 4/4 |
| phase155 vs release/retry clear | -5.176 (-1450.140 to +18.947) | -1.983 (-236.368 to +25.920) | 1/4 |

| Renderer and cell | First ms | Warm ms | Allocator cache before → after GiB | Clear ms | Process peak MLX GiB |
|---|---:|---:|---:|---:|---:|
| release/fit keep | 834.33 | 729.66 | 3.65 → 3.65 | 0.02 | 4.39 |
| release/retry keep | 1273.96 | 681.79 | 3.65 → 3.65 | 0.02 | 4.39 |
| release/fit clear | 778.08 | 678.61 | 3.65 → 0.00 | 4.04 | 4.39 |
| release/retry clear | 1464.22 | 752.34 | 3.65 → 0.00 | 4.19 | 4.39 |
| phase155/fit keep | 768.67 | 710.32 | 3.65 → 3.65 | 0.01 | 4.39 |
| phase155/retry keep | 1277.00 | 789.31 | 3.65 → 3.65 | 0.00 | 4.39 |
| phase155/fit clear | 797.35 | 712.16 | 3.65 → 0.00 | 3.99 | 4.39 |
| phase155/retry clear | 1433.12 | 734.76 | 3.65 → 0.00 | 3.87 | 4.39 |

## Engineering decision

The warmed gap versus release was largest in the original retry-and-retain path. Phase 155 was +109.436 ms slower there, with all four blocks unfavorable. At the same final sorted capacity, the other paired median deltas were −29.957 ms with fit and retained cache, +10.151 ms with fit and cleared cache, and −1.983 ms with retry and cleared cache. Clearing with retry moved the two baselines differently and these effects varied between blocks. This makes the retry and retained-cache combination a useful reproducer for the warmed gap in this matrix. It does not identify the allocation or runtime mechanism responsible.

With cache retained, the Phase 155 retry added a first-frame median of +499.924 ms. With the retry eliminated, clearing cache changed the Phase 155 first frame by +22.115 ms. Clear overhead is excluded from render timing and shown separately. Warm contrasts with a same-direction difference over 30 ms in at least three blocks: release/retry with cache, release/retry without cache, release/clear without retry, release/clear with retry. This is a descriptive check, not a significance test. Raw per-block values and all contrasts are in the audited JSON.

This isolates an extra full raster pass on the first transition frame. The cache intervention changes reusable allocation state inside a worker without discarding live arrays or instrumenting GPU clocks. It does not reset driver or compiled-kernel history and cannot establish the cause of the earlier warmed slowdown in more complex sequences. The data do not justify forcing a guessed capacity or clearing cache in normal rendering. Preserve the existing qualified renderer and keep default promotion gated.

Verified workers 32, resumed 0, maximum admitted utilization 32%, minimum admitted free memory 56%. Each start required two consecutive readings at or below 35%, at least two seconds apart, and the existing shared GPU lock, settling delay and memory admission. CPU verification checks the pinned source and dependency identities, admission timestamps, output hashes and checkpoint completeness.

## Reproduction

Run from this experimental checkout with the qualified Python interpreter and a fresh output name.

```sh
B=Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration
conda run --no-capture-output -n splat_apple python "$B/run_phase181_matched_capacity.py" --attest-m4 --out phase181_matched_NEW.json
python3 "$B/analyze_phase181.py" --report phase181_matched_NEW.json --out phase181_audit_NEW.json
```

Resume missing workers with `--resume-from` and a new output name. [Machine-readable effects](qualification_evidence/phase181/phase181_audit_1.json).
