# Phase 391 · First Room development localization readback

**Primary gate failed with 12 of 15 accepted.** The CPU-only localization used a fixed training-only map with 251 registered cameras, 44,676 landmarks and 310,412 observed point links. The original SQLite database contained all 255 training-role records and remained byte-identical. The 15 frozen development images were staged. No final-role pixels were opened. The original 255-registered-view gate remains incomplete. [Frozen primary contract](PHASE391_ROOM_251_DEV_LOCALIZATION_CONTRACT.md)

| Rejected view metadata rank | Failed check | Observed | Gate |
| ---: | --- | ---: | ---: |
| 194 | Inlier ratio | 0.146423 | ≥0.25 |
| 236 | Inlier reprojection p95 | 4.005809 px | ≤4 px |
| 300 | Occupied cells in 4×4 grid | 1 | ≥4 |

The twelve accepted poses passed all checks and use the original fixed PINHOLE intrinsics. Among those, the minimum inlier count was 291, the minimum inlier ratio was 0.354614, the median per-view p95 error was 2.481810 px and the worst was 3.955172 px. Independent CPU readback checked each result against the frozen role and neighbor identities, SE(3) validity and the original thresholds.

The pinned CPU toolchain was CPython 3.11.16, NumPy 2.4.6 and PyCOLMAP 3.13.0 on arm64. The retained Phase 326 helper sets its BLAS/OMP environment requests to three on import, overriding this phase's shell one-thread request. The numerical and role gates were as frozen. Source freeze `ceefaa4532b3191d52d20d8bf2366121a3316e67`.

- Private supervisor receipt `5d56d57292685daedb2ac932b93f8570f8dded8299affa9d3ab8b63106c67973`
- Private CPU log `0c4107b6c432c38fca294711623d43419983295ec43428fff643bdf652283969`

Preserve the twelve accepted poses and run the bounded matching fallback solely on the three rejected development views. [Fallback contract](PHASE391B_ROOM_DEV_FALLBACK_CONTRACT.md)
