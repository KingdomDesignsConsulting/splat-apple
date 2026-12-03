# Phase 158 radix histogram and memory traffic

**Rejected for integration after isolated qualification.** The ordinary radix kernel produces exclusive ranks in groups of 256, so an unsigned byte stores every possible rank from zero to 255. The experimental hook changes only that buffer dtype. Histogram values, scan offsets, starts, keys, indices, threadgroups, sentinel mapping, and the specialized final pass retain their original semantics. Per-block rank and histogram from an earlier digit cannot be reused once a stable scatter changes group membership.

| Workload | Block | Warm paired Δ ms | Max logical bytes avoided |
|---|---:|---:|---:|
| small | 0 | -0.845 | 0 |
| fullhd | 0 | -62.131 | 595,595,304 |
| highres | 0 | -33.467 | 1,306,517,280 |
| small | 1 | +0.138 | 0 |
| fullhd | 1 | +9.115 | 596,352,834 |
| highres | 1 | -25.567 | 1,307,836,944 |

The logical traffic estimate is three fewer bytes written and three fewer bytes read per ordinary rank. It does not measure actual DRAM traffic. End-to-end timings alternate paired modes within a worker; memory in those workers includes both modes. The experiment status is **PASS**, with 396 verified stable-permutation fixtures. Raw run outcome: complete.

The initial high-resolution signal led to a separate derived native snapshot and process-isolated qualification. Full HD keeps 32-bit ranks. In the final candidate comparison, high-resolution moderate warmed deltas against Phase 155 were -137.003, -145.266, -13.185, +4.489 ms. The route was observed in 4/4 target blocks. Material fallback slowdowns in at least two independent blocks, using the larger of 5 ms and 5% of Phase 155 time: highres_dense. Dense high-resolution still selected radix4. The comparison cannot attribute the observed dense timing variation to allocator history, driver state, or another source. That uncertainty prevents integration despite the scoped target gain.

[Exact derived native diff](qualification_evidence/phase156_163/rank8_native.patch).
