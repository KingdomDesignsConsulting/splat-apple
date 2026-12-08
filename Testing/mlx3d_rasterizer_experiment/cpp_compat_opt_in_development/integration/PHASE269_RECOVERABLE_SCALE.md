# Phase 269 recoverable 25,000-Gaussian training

Two independent synthetic seeds ran 160 synchronized steps at 256×256 using the frozen SH0 objective. Each ran the bounded 40-step edit policy. Checkpoints at steps 64 and 128 were restored with exact stored state and bitwise next RGB. The measurement is a short-to-intermediate recoverable synthetic training scope, separate from real-scene convergence.

| Seed | Final population | Warm ms | Final interactions | Maximum continuation error | Peak MLX MiB |
|---|---:|---:|---:|---:|---:|
| 26901 | 25,119 | 28.483 | 86,984 | 2.38e-07 | 110.29 |
| 26902 | 25,113 | 25.500 | 87,302 | 2.38e-07 | 110.29 |

The four private checkpoint files stay in the ignored local run directory. The public audit records file hashes, size, timings and admission. This does not extend the 50,000-row storage-only result to 50,000-point dynamic training.

[Worker audit](qualification_evidence/phase261_290/phase269-audit.json)
