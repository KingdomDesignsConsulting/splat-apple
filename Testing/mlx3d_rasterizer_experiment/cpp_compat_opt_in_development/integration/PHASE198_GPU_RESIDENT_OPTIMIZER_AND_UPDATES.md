# Phase 198 gpu resident optimizer and updates

| Population | Existing Adam warmed ms | Grouped compiled warmed ms | Maximum state/parameter absolute delta |
|---:|---:|---:|---:|
| 16 | 1.3945 | 1.0427 | 0 |
| 4096 | 1.5198 | 1.0289 | 0 |

The test preserves the pinned Adam equations and disabled bias correction. Parameters and float32 moments remain in MLX. The grouped compiled update is a numerically qualified microbenchmark and remains outside the training session because its isolated timing does not qualify a whole-step substitution. The current trainer has no population management, and the experiment deliberately uses a fixed population.
