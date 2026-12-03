# Phase 160 buffer reservation and capacity management

The exact existing guard was retained. Eight scene transition steps per worker exercised the 4,096 boundary, gradual replacement, repeated updates before a frame, returning to a large scene, and resolution changes without a fresh replacement. Original failure/retry and unsupported configuration coverage comes from source-identical CPU and Phase 155 qualification.

| Segment | Release ms | Phase 155 ms | Rank8 ms | Rank8 vs release, paired Δ ms | Rank8 vs Phase 155, paired Δ ms |
|---|---:|---:|---:|---:|---:|
| small_transition | 148.888 | 4.633 | 3.582 | -87.633 (-146.135 to -62.525) | -1.364 (-2.948 to +0.111) |
| small_transition_repeat | 5.448 | 3.821 | 3.537 | -0.832 (-4.445 to -0.451) | -0.417 (-1.537 to +1.200) |
| resolution_change | 3.922 | 4.953 | 4.102 | -0.103 (-0.549 to +1.792) | -1.540 (-3.775 to +2.984) |
| large_restore | 413.588 | 358.394 | 356.933 | -46.005 (-119.812 to -30.194) | -16.343 (-101.284 to +5.166) |

The temporal sequence deliberately includes both eligible and ineligible transitions. This signals the cost of handing inherited capacity to small scenes under the tested schedule. It does not justify broader automatic shrink or unbounded workspace retention. Prior +20% reserve and general prewarming lost on sorting or memory costs. Native scratch is graph-local and the MLX cache already reuses allocations; adding a scratch pool would need an explicit lifetime and reproducible gain.
