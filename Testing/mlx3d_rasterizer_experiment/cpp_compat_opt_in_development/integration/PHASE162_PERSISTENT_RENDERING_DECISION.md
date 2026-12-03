# Phase 162 persistent rendering

**Qualified for the bounded sequential matrix.** Phase 155 and rank8 both matched the release. The sequence includes repeated cameras, moving views, all three density classes at Full HD and high resolution, eight transition steps and a short idle. The fixed work sequence keeps workload-specific medians separate.

| Mode | Segment | Median p50 ms | Median p95 ms | Late minus early p50 ms |
|---|---|---:|---:|---:|
| release | continuous_small | 2.746 | 5.305 | +0.209 |
| release | fullhd_moderate | 311.740 | 323.459 | +1.004 |
| release | highres_moderate | 636.912 | 726.984 | -8.832 |
| integrated | continuous_small | 2.073 | 2.799 | +0.043 |
| integrated | fullhd_moderate | 282.228 | 293.372 | +5.201 |
| integrated | highres_moderate | 557.733 | 584.157 | -18.613 |
| rank8 | continuous_small | 2.176 | 3.013 | -0.053 |
| rank8 | fullhd_moderate | 278.827 | 289.957 | +4.004 |
| rank8 | highres_moderate | 479.084 | 492.791 | -1.726 |

The high-water process counters stayed within the allocator guard. The final transition window active deltas were -47.73, -47.73, -47.73, -47.73 MiB. This sequence does not establish unbounded-lifetime behavior, detailed thermal attribution, or shared renderer concurrency. No new camera or scene cache was accepted.
