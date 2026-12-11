# Phase 387 · Three-lane convolution input VJP

**Passed the native exactness and full training-step cost gates on all four frozen Kitchen and Room states.** The experimental candidate preserves the original five-moment forward and limits convolution backpropagation to the three RGB-dependent lanes. The test used source `508d80d6e3e069df5f7cf9520a20a7fcc69c9fb8` on the pinned M4 stack. Independent CPU readback verified all 65 manifest files against GitHub. [Frozen contract and reproduction](PHASE387_THREE_LANE_LOSS_CONTRACT.md)

| Scene | Training state | View | v4 / candidate median ms | Median paired candidate/v4 | Median paired savings | Paired p90 |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| Kitchen | active | `train-0049` | 81.986 / 77.264 | 0.926267× | 7.37% | 0.980167× |
| Kitchen | ordinary | `train-0000` | 82.485 / 77.031 | 0.933208× | 6.68% | 0.944147× |
| Room | active | `train-0138` | 21.947 / 20.031 | 0.917898× | 8.21% | 0.957541× |
| Room | ordinary | `train-0168` | 19.290 / 17.838 | 0.921895× | 7.81% | 0.940593× |

Measure scope is an actual v4 session update through explicit synchronization, restored to the same starting state for each arm. Two balanced warm pairs preceded twelve measured pairs per case, split equally by order. The candidate carries the Phase 386 immutable filters, prepared once per scene worker at 5.703 ms and 3.414 ms, with a 264-byte logical payload outside the warm timer. The full-step ratios cover the combined candidate versus untouched v4. The earlier filter-only comparison is separate evidence.

All eight independent horizontal and vertical convolution VJP comparisons matched the full route on the three active slices. The four detached and actual loss/cotangent comparisons, RGB, five gradients, optimizer, 19 decoded tensors, headers and full checkpoint files were exact. The auditor compared the archived intermediate digests, decoded the actual checkpoint files and recomputed paired statistics from raw durations.

Kitchen admitted at 5% and 6% with 63% free memory. Room admitted at 0% and 10% with 62% free. Confirmations were at least 2.13 seconds apart. The two workers used one serial lease for 131.860 seconds and encountered nine busy readings. Lowest sampled free memory was 60%, and largest observed MLX live plus cache was 621,845,580 bytes. Only prepared training images were used.

| Private evidence | SHA-256 |
| --- | --- |
| Supervisor report | `44ba9d73a8585bb1639c9b41cca54d99025a41353935eaac114addbc525b3359` |
| Kitchen worker | `2b8f8c489ea4fb5586d5ac2c2e824c62869a2fc704e4c0523fa13977f53c4072` |
| Room worker | `a6f80183b3e33f5f95191569297726fdfc222faf8a35e9ae8512bfd58eca218e` |

**Decision.** Advance the frozen candidate to sustained Room training and cold recovery across real population edits. This result covers four fixed training states and a fixed-target RGB derivative. The next gate checks a longer trajectory against exact v4. [Phase 386 attribution](PHASE386_LOSS_WORK_RESULTS.md)
