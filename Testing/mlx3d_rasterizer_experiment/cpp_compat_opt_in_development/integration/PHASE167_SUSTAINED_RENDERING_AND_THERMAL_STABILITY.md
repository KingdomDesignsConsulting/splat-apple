# Phase 167 sustained rendering and thermal observations

**Bounded in the measured session.** A single verified Phase 155 process ran 2,483 synchronized real-scene frames in 180.09 seconds. It used continuous Bonsai, mixed resolution, and alternating Fern/Bonsai replacement with a two-second idle transition. Identical workload and camera states checked throughout the run preserved their RGB hashes. The parent verified one worker and the audit reconciled all saved segment timings. A segment checkpoint does not stand in for restarting the same process.

| Segment | Frames | Duration s | Continuous p50 ms | p95 ms | Early-to-late window Δ ms |
|---|---:|---:|---:|---:|---:|
| continuous | 657 | 60.04 | 77.669 | 108.306 | +24.844 |
| replacements | 1,023 | 60.02 | 41.351 | 110.303 | +6.144 |
| resolutions | 803 | 60.02 | 60.141 | 130.585 | +3.731 |

Observed maxima in MiB: live 61.8, peak 531.5, cache 4572.1, RSS 398.5. Minimum sampled free memory was 56%. The mixed and replacement windows change workload, so their drift is descriptive. No indefinite memory stability or clock attribution follows from these results.

Recorded pmset observations: Note: No CPU power status has been recorded; Note: No performance warning level has been recorded; Note: No thermal warning level has been recorded. Stop reason: scheduled completion.
