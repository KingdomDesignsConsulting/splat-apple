# Phase 156 sparse Full HD fallback regression

**Not reproduced.** The earlier mixed-mode worker measured +34.643 ms warmed. Four new counterbalanced process blocks used one renderer per process and identical cameras within each seed. Seed 12349 repeats the original scene; the remaining three are independent. All 16 workers used radix4 and had equal sorted slots and bitwise RGB within each block. The prespecified investigation screen was +5 ms in at least three blocks.

| Mode | First ms | Warm ms | First paired Δ ms | Warm paired Δ ms |
|---|---:|---:|---:|---:|
| release | 142.983 | 114.458 | +0.000 (+0.000 to +0.000) | +0.000 (+0.000 to +0.000) |
| host | 141.940 | 100.313 | -1.511 (-9.061 to +5.276) | -0.328 (-9.584 to +61.639) |
| prior | 130.279 | 76.543 | -6.474 (-26.267 to +0.583) | -1.870 (-27.434 to +1.304) |
| integrated | 135.944 | 95.310 | -7.600 (-17.641 to +3.348) | -3.751 (-9.989 to +4.532) |

The integrated warmed block deltas were +4.532, +0.138, -7.640, -9.989 ms. The earlier observation remains valid as a single mixed-mode result. Process isolation and matching actual dispatch remove two confounds, but the data do not establish why the old measurement differed. `pmset` samples show only warning availability and cannot attribute GPU frequency or contention. No fallback runtime change is justified by this comparison.
