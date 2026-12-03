# Phase 172 dense QHD resource history

**Unresolved, with a narrowed history effect.** Five moderate QHD frames precede an identical dense scene under the release and Phase 155 paths. Reconstructing the adapter resets instance state and logical reserve while retaining process-level cache history. Phase 155 warmed paired median versus release was +85.045 (-5.221 to +208.384) ms. Reconstruction was -8.866 (-18.593 to -2.996) ms. Every block used matching dense radix4 slots and RGB. The predecessor reserve was carried across update in the ordinary modes, while reconstruction starts with zero. The prior native renderer was no longer reachable in 12/12 observations.

| Block | Mode | First ms | Warm ms | Paired warmed Δ ms | Post-update live / cache MiB |
|---|---|---:|---:|---:|---:|
| 0 | release | 2864.37 | 656.47 | +0.00 | 72.1 / 3719.4 |
| 0 | phase155 | 2865.19 | 827.69 | +166.43 | 72.1 / 3719.4 |
| 0 | reconstruct | 1222.20 | 660.43 | -18.59 | 72.1 / 3692.7 |
| 1 | phase155 | 1219.37 | 654.89 | -5.22 | 72.1 / 3719.1 |
| 1 | reconstruct | 712.97 | 658.39 | -3.00 | 72.1 / 3692.4 |
| 1 | release | 1202.89 | 657.53 | +0.00 | 72.1 / 3719.1 |
| 2 | reconstruct | 737.04 | 649.73 | -11.25 | 72.1 / 3691.7 |
| 2 | release | 1236.27 | 658.63 | +0.00 | 72.1 / 3718.4 |
| 2 | phase155 | 1275.05 | 857.24 | +208.38 | 72.1 / 3718.4 |
| 3 | reconstruct | 812.92 | 649.99 | -6.48 | 72.1 / 3695.6 |
| 3 | phase155 | 1250.10 | 655.89 | +3.66 | 72.1 / 3722.3 |
| 3 | release | 1213.84 | 653.88 | +0.00 | 72.1 / 3722.3 |

Reconstruction changes the first sizing path as well as instance state. Existing source can grow and rerender when the inherited reserve is too small. The data do not uniquely attribute subsequent warmed penalties to that retry, allocator reuse, driver state, or GPU clocks. Automatic reconstruction remains out of the runtime.
