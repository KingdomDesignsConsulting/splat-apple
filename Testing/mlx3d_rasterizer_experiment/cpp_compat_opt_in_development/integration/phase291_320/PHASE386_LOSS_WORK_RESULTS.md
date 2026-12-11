# Phase 386 · Exact loss attribution and Gaussian filter reuse

**Exactness passed. The material full-step cost screen failed in all four cases.** Retain the frozen v4 loss. The native workers ran the experiment at `00b764900cd8d1184971f4dd997fef267fbc6f7a` with the exact four Phase 383/384 update states. The CPU auditor verified all 62 native manifest files against their pinned GitHub blobs. [Frozen experiment and reproduction](PHASE386_LOSS_WORK_CONTRACT.md)

## Full-step cost

| Scene | State | Camera | v4 / candidate median ms | Median paired ratio | Paired p90 | 0.98× gate |
| --- | --- | --- | ---: | ---: | ---: | --- |
| Kitchen | active | `train-0049` | 79.066 / 78.795 | 0.996801× | 1.001932× | Fail |
| Kitchen | ordinary | `train-0000` | 81.572 / 81.301 | 0.993631× | 1.002832× | Fail |
| Room | active | `train-0138` | 22.289 / 22.180 | 0.996434× | 1.107459× | Fail |
| Room | ordinary | `train-0168` | 18.559 / 18.753 | 1.011222× | 1.072935× | Fail |

An independent CPU audit recomputed all 12 balanced measured pairs per case after two warm pairs, and reopened the baseline and candidate checkpoints. All loss values, RGB cotangents, rendered RGB, five gradients, Adam state, all 19 checkpoint tensors, headers and complete files matched. The candidate materialized the same two immutable filters once per worker. Their payload was 264 bytes. Observed setup was 7.234 ms in Kitchen and 3.323 ms in Room, recorded outside the warm complete-step timer.

## Loss attribution

| Scene | State | Intact loss + RGB VJP ms | Filter creation ms | Horizontal forward ms | Vertical forward ms | Horizontal input VJP ms | Vertical input VJP ms |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Kitchen | active | 36.140 | 0.286 | 7.525 | 7.530 | 7.521 | 7.543 |
| Kitchen | ordinary | 36.095 | 0.280 | 7.492 | 7.532 | 7.532 | 7.570 |
| Room | active | 11.227 | 0.234 | 2.579 | 2.614 | 2.634 | 2.592 |
| Room | ordinary | 11.215 | 0.237 | 2.580 | 2.627 | 2.637 | 2.591 |

Independent readback recomputed the seven diagnostic samples per state after two warmups and verified all split loss and RGB cotangent signatures against the intact path. These are separately fenced measurements. They include individual dispatch and synchronization overhead and cannot be summed into a complete-step estimate. Every convolution forward and input-VJP measurement was considerably larger than filter creation.

## Resource and decision record

Two fresh workers ran serially under the machine-wide lease for 66.456 seconds, with three busy readings before Kitchen was admitted. Kitchen admitted at 8% and 7%, with 65% free memory. Room admitted at 5% and 7%, with 62% free memory. The admission samples were separated by at least 2.14 seconds, the minimum sampled free memory was 61%, and the largest sampled live-plus-cache observation was 584,981,580 bytes. Only prepared training targets were used.

| Private evidence | SHA-256 |
| --- | --- |
| Supervisor | `7ae096e40faae4a4e9d26296c0e909f3c3590a531dd202c48aae040157dc1c98` |
| Kitchen worker | `45a7b8c5a8e3a70a3f32f09013f1469428430bd64a43b528dbd4efcd28e9e59b` |
| Room worker | `73cbdf96c5616d10ef1bcb02ba8ae311952e39fd8b00a2f43f6e731217a81cac` |

**Next action.** Test a new opt-in reduction in grouped-convolution work or intermediate traffic before proposing a runtime change. Preserve the five-moment arithmetic and establish exact loss and RGB-VJP parity before any integrated timing. Use the same four complete-step fixtures and matched admission policy for the next cost decision. [Phase 384–385 closeout](PHASE384_385_OVERNIGHT_RESULTS.md)
