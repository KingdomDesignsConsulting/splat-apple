# Phase 225 integrated training repeat and stage costs

Both blocks used identical synthetic inputs and independent workers at 4,096 Gaussians and 256×256. Execution order reversed between blocks. The phase was run after initial integration to test the variance seen in its control.

| Block | Backend | First step ms | Warm step ms | 40 steps s |
| --- | --- | --- | --- | --- |
| 0 | native | 82.74 | 87.11 | 3.43 |
| 0 | candidate | 89.87 | 74.99 | 3.13 |
| 1 | native | 70.97 | 86.52 | 3.49 |
| 1 | candidate | 84.46 | 72.06 | 2.98 |

| Block | Synchronized diagnostic | Phase 200 ms | Candidate ms |
| --- | --- | --- | --- |
| 0 | projection | 12.34 | 14.95 |
| 0 | tile sort | 17.75 | 8.09 |
| 0 | forward | 3.05 | 3.17 |
| 0 | loss and image vjp | 44.82 | 39.70 |
| 0 | forward with vjp | 7.80 | 7.49 |
| 0 | projection with vjp | 21.90 | 19.62 |
| 0 | full render | 21.48 | 19.02 |
| 0 | full objective vjp | 79.48 | 67.17 |
| 0 | adam | 6.57 | 7.94 |
| 1 | projection | 12.10 | 16.05 |
| 1 | tile sort | 22.05 | 8.95 |
| 1 | forward | 6.49 | 3.51 |
| 1 | loss and image vjp | 46.44 | 37.82 |
| 1 | forward with vjp | 10.74 | 9.81 |
| 1 | projection with vjp | 26.35 | 27.90 |
| 1 | full render | 30.87 | 22.79 |
| 1 | full objective vjp | 98.50 | 75.92 |
| 1 | adam | 10.92 | 7.34 |

The diagnostics are medians of five post-first samples. Render, projection and compositor are recomputed in several probes. Do not add these measurements. The objective VJP includes projection and rasterization. The separate Adam measurement uses evaluated gradients and synchronized updates to warmed state.

[Audited repetitions](qualification_evidence/phase201_230/phase225_repeat_1_audited.json)
