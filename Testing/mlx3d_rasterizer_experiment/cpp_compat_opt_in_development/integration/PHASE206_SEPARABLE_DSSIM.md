# Phase 206 separable DSSIM and image VJP

The float32 objective retains 0.8 L1 + 0.2 DSSIM and the 11×11 Gaussian with zero padding. Pack the five SSIM moments as a batch and apply the horizontal and vertical one-dimensional filters. Maximum absolute objective error was 2.98e−8. Maximum absolute image-gradient error was 1.49e−8 across five shapes from 1×3 to 256×256. Numeric equivalence is tolerance based.

| Workload | Original ms | Separable ms | Original MiB | Separable MiB |
|---|---:|---:|---:|---:|
| 4096x128 | 39.22 | 37.35 | 14.61 | 20.03 |
| 4096x256 | 68.09 | 56.31 | 35.22 | 56.75 |

Carry forward the objective because the larger matched workload improved. Packing moment images increases measured peak memory. Benchmarks used one independently admitted worker per mode and shape.

[Audited contract and performance](qualification_evidence/phase201_230/phase206_loss_1_audited.json)
