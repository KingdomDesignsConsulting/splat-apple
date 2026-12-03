# Phase 184 warmed allocation history decision

The diagnostic controlled the inherited reserve, data, camera and final radix work. The three modes used exact Phase 182, a synchronized native-count observation without another reduction, and a lazy native-count path. The last two modes got the already verified exact reserve for that seed at the same composite hook. That reserve lookup is an oracle for attribution and has no production role. All modes retained cache.

| Paired comparison | First-frame delta ms | Warm median delta ms | Late median delta ms | 25-frame total delta ms |
|---|---:|---:|---:|---:|
| preflight minus sync counts | +63.93 (-1.89 to +721.12) | +16.30 (-10.90 to +17.73) | +142.71 (-27.33 to +218.99) | +2021.55 (-133.64 to +4842.59) |
| sync counts minus lazy counts | -51.50 (-93.86 to +135.81) | -0.01 (-8.46 to +13.65) | -56.45 (-204.94 to -7.35) | -1293.75 (-1888.83 to +576.85) |
| preflight minus lazy counts | -7.89 (-55.10 to +856.93) | +13.18 (-12.81 to +31.05) | +5.64 (-34.68 to +175.27) | +1427.40 (-956.00 to +2953.76) |

| Mode | Transition cache GiB | First-frame cache GiB | Last-frame cache GiB | Last-frame live GiB | Peak MLX GiB |
|---|---:|---:|---:|---:|---:|
| preflight | 3.6478 | 5.8635 | 5.8954 | 0.1038 | 4.3928 |
| sync_counts | 3.6478 | 5.9691 | 5.9074 | 0.1038 | 4.3928 |
| lazy_counts | 3.6478 | 5.9769 | 5.9059 | 0.1038 | 4.3928 |

Each cell is the median and full paired block range. Late timing uses the final ten frames. Allocator observations are process-wide live, cached, and peak allocations. They cannot identify buffer composition or physical deallocation.

Matched native routes and capacity in all 4 seeds. 200 bitwise RGB comparisons passed.

## Decision

Partial attribution. Exact Phase 182 was 16.30 ms slower at the paired warmed median than synchronized counts alone, in three of four blocks. The synchronized and lazy controls differed by about zero at the warmed median. The median first-frame retained-cache difference of the full count reduction was about 5.67 MB versus the synchronized control, with large seed-specific allocator variation. Together these results motivate reducing the wide intermediate. Persistent allocator or driver causality remains unresolved.

The evidence audit verified 12 fresh GPU workers and 0 reused workers. The highest admitted GPU reading was 12% and the lowest free memory at admission was 57%. Each worker required two consecutive readings at or below 35% at least two seconds apart. The source and dependency hashes are recorded in the machine-readable audit.

[Verified audit](qualification_evidence/phase184/phase184_history_1_audit.json).
