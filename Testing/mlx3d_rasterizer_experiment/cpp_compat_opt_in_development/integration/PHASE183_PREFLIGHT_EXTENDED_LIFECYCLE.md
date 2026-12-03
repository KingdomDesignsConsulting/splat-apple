# Phase 183 preflight extended lifecycle

Four seed blocks followed the Phase 182 moderate-to-dense QHD transition through 100 uninterrupted dense frames in each of three fresh process modes. Scene replacement used the normal API. Workers retained their allocator cache and began with the same native reserve in each block. The fixed camera kept the projected workload constant while we measured cumulative performance. Camera-motion replay belongs to the reconstructed-scene qualification.

The frozen original release `0063302` and Phase 155 `c9e7c1a` each issued two first-frame radix sorts. The exact Phase 182 candidate issued one, with matching projected counts and final slots. All 800 candidate-to-control RGB comparisons matched bitwise.

## Paired cumulative performance

Candidate minus baseline in milliseconds. Negative values favor preflight. Each cell gives the median, full four-block range, and number of favorable blocks.

| Frame | Render vs Phase 155 | Render vs release | Elapsed vs Phase 155 | Elapsed vs release |
|---:|---:|---:|---:|---:|
| 1 | -1073.3 (-1578.8 to -435.3), 4/4 | -1185.4 (-2150.8 to +267.3), 3/4 | -1115.1 (-2906.4 to -450.1), 4/4 | -1195.8 (-2518.4 to +236.9), 3/4 |
| 5 | -632.1 (-1167.7 to +404.1), 3/4 | -1199.1 (-4010.5 to -943.9), 4/4 | -946.4 (-3248.1 to -373.3), 4/4 | -1123.1 (-5377.5 to -665.1), 4/4 |
| 10 | -380.1 (-1048.5 to +934.5), 3/4 | -1209.7 (-4221.4 to -864.6), 4/4 | -222.7 (-5331.5 to +1585.6), 2/4 | -1013.5 (-3960.5 to -530.2), 4/4 |
| 25 | +105.9 (-1385.8 to +1955.0), 2/4 | -969.6 (-3123.0 to -319.9), 4/4 | -1020.5 (-10517.9 to +7828.1), 3/4 | +127.7 (-908.2 to +1713.6), 2/4 |
| 50 | +503.2 (-421.6 to +2914.7), 1/4 | -834.3 (-2265.6 to +439.7), 3/4 | -709.0 (-16353.7 to +11205.7), 2/4 | +1239.2 (-640.9 to +6218.1), 2/4 |
| 100 | +1981.5 (+794.3 to +4737.0), 0/4 | -656.5 (-2180.9 to +2416.0), 3/4 | -979.0 (-19816.8 to +22031.2), 2/4 | +3871.2 (-567.2 to +15526.0), 2/4 |

With scene setup, initialization, all five predecessor renders and scene update included, paired render totals at 100 frames were +1126.2 ms (+797.7 to +1842.8 ms), 0/4 versus phase155 and -783.9 ms (-11701.5 to +4759.4 ms), 3/4 versus release.

| Seed | Phase 155 cumulative crossings | Release cumulative crossings |
|---:|---|---|
| 19141 | 7 (no lead), 8 (lead), 30 (no lead) | 29 (no lead), 32 (lead) |
| 19142 | 4 (no lead), 5 (lead), 14 (no lead) | No crossover |
| 19143 | 3 (no lead) | 68 (no lead), 99 (lead) |
| 19144 | 80 (no lead) | 2 (lead), 37 (no lead), 43 (lead), 48 (no lead), 53 (lead), 54 (no lead) |

Render totals sum each block's actual per-frame completion times. Elapsed totals use the same monotonic clock across the uninterrupted sequence and include trace bookkeeping, checksum verification, allocator observations, and the in-loop memory-pressure probes. Per-frame render timing starts immediately before render API invocation and ends after MLX evaluation of RGB.

## Absolute measurements

| Mode | First ms | Warm median ms | Warm p95 ms | Early warm median ms | Late warm median ms | Initialization ms | Update ms | Peak MLX GiB | Cache at transition GiB | Final live GiB | Final cache GiB | Final peak RSS GiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| release | 2871.543 | 878.070 | 1078.721 | 878.977 | 879.337 | 267.695 | 41.298 | 4.393 | 3.648 | 0.104 | 5.802 | 0.186 |
| phase155 | 2456.348 | 861.871 | 1010.881 | 854.984 | 854.089 | 234.420 | 91.902 | 4.393 | 3.648 | 0.104 | 5.806 | 0.194 |
| preflight | 1600.497 | 884.412 | 993.176 | 926.123 | 882.126 | 219.504 | 48.514 | 4.393 | 3.648 | 0.104 | 5.904 | 0.195 |

Exact preflight cost was 5.277 ms median (4.266 to 15.889 ms), including materialization of the geometry required for the projected count.

## Decision

Keep the first-frame benefit scoped to short or transition-heavy workloads. All four 100-frame synchronized render totals favored Phase 155. Sequence elapsed time including verification overhead was mixed. The timing bands and observed crossings are specific to this synthetic M4 QHD fixture and its allocator history. Phase 184 tests whether count reduction or synchronization contributes to the warmed penalty at identical native dispatch and capacity.

At 100 frames, paired render delta versus the frozen release was -656.5 ms (-2180.9 to +2416.0 ms), 3/4. The corresponding Phase 155 result determines whether the experiment improves on the current opt-in recommendation.


The audit verified 12 new and 0 reused complete workers. Maximum admitted GPU use was 33%. Free memory stayed at or above 58% at admission and 35% at in-worker checks. Every worker had two consecutive admission readings at or below 35%, at least two seconds apart.

Raw report SHA-256 `7840be5f26cea2b6193270c83d39920519e609f4a8248fddc873636ef1edba13`. Pinned worker dependency digest `c4ed4b3acba61a083a5a23fbd9388f1ccbdd44579c7b951506393115f4e730fa`. Exact Phase 182 candidate SHA-256 `4b9e43ebb5ccbec17ede2d0dba3afdebacd298b88a40150664cfaa0df2008443`.

## Reproduction

```sh
B=Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration
conda run --no-capture-output -n splat_apple python "$B/run_phase183_preflight_lifecycle.py" --attest-m4 --out phase183_lifecycle_NEW.json
python3 "$B/analyze_phase183.py" --raw phase183_lifecycle_NEW.json --audit phase183_audit_NEW.json
```

[Verified audit](qualification_evidence/phase183/phase183_lifecycle_1_audit.json).
