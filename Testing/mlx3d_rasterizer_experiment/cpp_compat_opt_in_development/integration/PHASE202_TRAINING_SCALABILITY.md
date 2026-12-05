# Phase 202 training scalability

Eight completed baseline cells used four seeded synthetic cameras, three training views and a held-out view. Each cell ran ten steps with the same initialization and target within each comparison. Warm latency excludes the first two steps. These flat color targets measure compute scale and do not represent reconstruction quality.

| Workload | Footprint | Backend | Warm ms | Peak MiB |
|---|---|---|---:|---:|
| 64x48x36 | s0.11 | native | 25.44 | 1.24 |
| 64x48x36 | s0.11 | reference | 30.10 | 27.00 |
| 64x128x128 | s0.11 | reference | 75.57 | 336.33 |
| 64x128x128 | s0.11 | native | 31.75 | 7.04 |
| 1024x128x128 | s0.07 | native | 27.14 | 8.96 |
| 4096x128x128 | s0.025 | native | 31.18 | 14.62 |
| 4096x128x128 | s0.14 | native | 33.82 | 16.77 |
| 4096x256x256 | s0.035 | native | 63.21 | 35.51 |

The largest matched native workload was 4,096 Gaussians at 256×256. It recorded 17,751 interactions in the first-camera stage probe. The 128×128 dense fixture had 40,041. Probes use the post-training model and describe this workload only. Beyond the original native planner guard, increasing the point count needs a different pre-allocation bound.

[Raw trials](qualification_evidence/phase201_230/phase202_scaling_1.json) · [Audited matrix](qualification_evidence/phase201_230/phase202_scaling_1_audited.json)
