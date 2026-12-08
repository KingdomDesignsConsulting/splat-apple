# Phase 288 — Extended dynamic training and recovery

Two 840-step SH0 synthetic workers started at 25,000 Gaussians and 256×256. The same frozen objective ran throughout. Each worker completed 21 population transactions and resumed from restored checkpoints at steps 240, 480 and 800. Six restores reproduced stored state exactly and reproduced the next RGB bitwise. The largest next-state absolute difference was 4.769e-7. Subsequent steps continued on the restored instance. Long-trajectory equality against an uninterrupted instance remains unmeasured.

| Seed | Elapsed (s) | First step (ms) | Warm median (ms) | Early / late median (ms) | Final population | Sampled interactions |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 28800 | 23.805 | 36.55 | 27.34 | 26.04 / 28.64 | 25,651 | 88,087 |
| 28801 | 23.877 | 27.69 | 27.66 | 25.28 / 27.98 | 25,658 | 87,900 |

Elapsed includes save, restore, paired next-step checks, and resource diagnostics. Throughput including those costs was 35.18–35.29 views and iterations per second. Maximum peak MLX was 111.12 MiB. Last-step live MLX was 11.50 MiB in both workers, with 152.83–153.49 MiB allocator cache and 152.31–155.31 MiB RSS. Checkpoints were 4.84–4.92 MB, saving in 7.47–10.01 ms and loading in 3.83–6.10 ms. No thermal warning was recorded. Maximum admitted GPU was 22% and minimum free memory was 74%. [Complete per-step measurements and recovery receipts](qualification_evidence/phase261_290/phase288-audit.json)

Phase 276 establishes the larger short recoverable configuration of 50,000 points at 512×512 for 160 steps. Phase 288 establishes the longer 840-step synthetic configuration at 25,000 points. Neither measures sustained full-resolution real-scene reconstruction.
