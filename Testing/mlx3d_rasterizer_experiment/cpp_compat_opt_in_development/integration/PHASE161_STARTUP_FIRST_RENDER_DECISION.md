# Phase 161 startup and first render

| Process startup component | Release ms | Phase 155 ms | Rank8 ms | Rank8 vs Phase 155 paired Δ ms |
|---|---:|---:|---:|---:|
| imports_ms | 718.278 | 720.970 | 694.743 | -2.109 (-67.984 to +20.788) |
| reference_ms | 71.898 | 0.003 | 0.001 | -0.002 (-0.005 to -0.000) |
| scene_preparation_ms | 333.601 | 340.841 | 327.482 | -6.102 (-54.869 to +8.139) |
| verified_load_ms | 195.101 | 186.484 | 202.531 | +17.100 (-13.801 to +21.416) |
| construction_ms | 10.779 | 10.539 | 10.930 | +0.217 (-0.949 to +1.952) |
| first_use_ms | 221.903 | 211.254 | 228.694 | +18.659 (-14.252 to +21.563) |

| Segment | Release ms | Phase 155 ms | Rank8 ms | Rank8 vs release, paired Δ ms | Rank8 vs Phase 155, paired Δ ms |
|---|---:|---:|---:|---:|---:|
| startup | 14.818 | 14.475 | 14.745 | -0.429 (-0.662 to +2.133) | +0.361 (-1.259 to +1.914) |
| fullhd_sparse_first | 141.781 | 133.156 | 132.851 | -8.206 (-24.077 to +3.101) | -1.458 (-9.716 to +1.545) |
| fullhd_moderate_first | 489.070 | 480.129 | 443.498 | -36.005 (-537.306 to +203.191) | -26.878 (-49.201 to +74.223) |
| highres_moderate_first | 895.878 | 1149.178 | 801.829 | -9.784 (-1124.347 to +754.576) | -18.495 (-962.303 to +252.264) |

`first_use_ms` includes loader verification, construction and the first synchronized small frame. Imports and preparation of the benchmark's complete scene set are recorded separately. Processes may share Metal driver caches. The rank8 snapshot adds a verified derivation and module load. Prewarming remains excluded because previous end-to-end qualification did not establish a net benefit.
