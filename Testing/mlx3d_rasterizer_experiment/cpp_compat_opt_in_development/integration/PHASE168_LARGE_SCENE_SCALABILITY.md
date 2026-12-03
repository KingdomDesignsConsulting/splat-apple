# Phase 168 large-scene scalability

The paired sweep increased from 100k to 2M Gaussians. The tested envelope includes 1M at 2560×1440 and 2M at 1920×1080 with smaller log-scales. Population, resolution, and the controlled footprint all appear in the configuration. Rows with changed footprint or geometry are measured operating points, not a linear population-only scaling curve. This run does not establish 2M at QHD, 4K readiness, or the hardware failure limit.

| Workload | Resolution | Phase 155 first ms | Release / Phase 155 warm ms | Phase 155 p95 ms | Phase 155 FPS | Paired Δ ms (range) |
|---|---|---:|---:|---:|---:|---:|
| 100000_640x360 | 640x360 | 26.483 | 18.482 / 14.989 | 16.412 | 66.7 | -2.723 (-2.723 to -2.723) |
| 500000_1920x1080 | 1920x1080 | 243.332 | 216.291 / 221.401 | 235.576 | 4.5 | +1.992 (+1.992 to +1.992) |
| 700000_2560x1440 | 2560x1440 | 557.890 | 518.294 / 514.243 | 525.365 | 1.9 | -3.271 (-3.271 to -3.271) |
| 1000000_2560x1440 | 2560x1440 | 500.654 | 476.215 / 476.293 | 485.724 | 2.1 | +0.078 (+0.078 to +0.078) |
| 2000000_1920x1080 | 1920x1080 | 348.786 | 334.729 / 332.677 | 338.551 | 3.0 | -5.671 (-5.671 to -5.671) |

| Workload | Mode | Peak MLX MiB | Max live MiB | Max cache MiB | Max RSS MiB | Max sorted slots |
|---|---|---:|---:|---:|---:|---:|
| 100000_640x360 | release | 55.8 | 13.0 | 56.5 | 100.5 | 1,070,090 |
| 100000_640x360 | phase155 | 55.8 | 13.0 | 56.5 | 90.8 | 1,070,090 |
| 500000_1920x1080 | phase155 | 1621.0 | 75.3 | 1628.6 | 223.6 | 23,676,309 |
| 500000_1920x1080 | release | 1604.9 | 75.3 | 1628.6 | 229.2 | 23,676,309 |
| 700000_2560x1440 | release | 3598.3 | 114.3 | 3644.6 | 256.8 | 54,469,327 |
| 700000_2560x1440 | phase155 | 3598.3 | 114.3 | 3644.6 | 256.2 | 54,469,327 |
| 1000000_2560x1440 | phase155 | 3134.9 | 145.3 | 3195.4 | 298.2 | 46,430,409 |
| 1000000_2560x1440 | release | 3134.9 | 145.3 | 3195.4 | 310.0 | 46,430,409 |
| 2000000_1920x1080 | release | 1944.3 | 229.8 | 2044.2 | 416.4 | 25,165,908 |
| 2000000_1920x1080 | phase155 | 1944.3 | 229.8 | 2044.2 | 410.6 | 25,165,908 |

All 30 comparisons passed. The high-resolution older control plus dense Phase 164 results illustrate why sorted slots and compositing matter alongside Gaussian count. Continue tracking duplicate budget and memory handoff in application workloads.
