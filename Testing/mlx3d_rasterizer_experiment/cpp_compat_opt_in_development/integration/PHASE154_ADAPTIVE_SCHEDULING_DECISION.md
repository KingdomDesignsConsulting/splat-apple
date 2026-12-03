# Phase 154 adaptive scheduling comparison

**PASS.** The selector examines explicit attestation, geometry, tile count and actual sorted slots. It incurs no new readback and preserves explicit sorting. Out-of-band sizes and unsupported devices fall back. Automatic active sizing remains off. Independent density probes support dispatch and parity observations, with one sparse and one dense process per workload. For timings below, the control is the exact frozen release adapter.

| Moderate workload | Mode | First Δ ms | Warm Δ ms | Warm wins |
|---|---|---:|---:|---:|
| small | release | +0.000 | +0.000 | 0/4 |
| small | host | -6.090 | -0.341 | 4/4 |
| small | explicit | +2.501 | -0.081 | 2/4 |
| small | prior | -5.409 | -0.279 | 3/4 |
| small | integrated | -5.861 | +0.023 | 2/4 |
| fullhd | release | +0.000 | +0.000 | 0/4 |
| fullhd | host | -26.848 | +3.142 | 1/4 |
| fullhd | explicit | -26.148 | -29.295 | 4/4 |
| fullhd | prior | -52.203 | -29.303 | 4/4 |
| fullhd | integrated | -54.121 | -28.149 | 4/4 |
| highres | release | +0.000 | +0.000 | 0/4 |
| highres | host | -33.371 | +6.097 | 1/4 |
| highres | explicit | -3.934 | -0.839 | 3/4 |
| highres | prior | -8.956 | +3.914 | 2/4 |
| highres | integrated | -35.071 | +1.549 | 2/4 |

18 comparison workers retained. Deltas are paired within a worker; moderate medians aggregate across fresh processes. First observations share driver caches, and per-worker memory is mixed-mode. The Phase 150 measurements provide mode-isolated memory. [Raw comparison and actual route traces](qualification_evidence/phase147_155/).

### Observed dispatch and overhead

| Workload | Density | Observed native routes | Slot range |
|---|---|---|---:|
| small | sparse | MLX fallback ×1 | 18,565–18,565 |
| small | moderate | MLX fallback ×4 | 45,155–46,092 |
| small | dense | MLX fallback ×1 | 52,256–52,256 |
| fullhd | sparse | _radix_tile_argsort ×1 | 10,242,636–10,242,636 |
| fullhd | moderate | _selective_final3_argsort ×4 | 33,087,206–33,154,187 |
| fullhd | dense | _radix_tile_argsort ×1 | 41,313,194–41,313,194 |
| highres | sparse | _radix_tile_argsort ×1 | 16,150,948–16,150,948 |
| highres | moderate | _radix_tile_argsort ×4 | 54,421,256–54,526,961 |
| highres | dense | _radix_tile_argsort ×1 | 68,581,950–68,581,950 |

504 cross-mode frame comparisons and 18 instrumented-to-control comparisons matched bitwise. Median Python selector overhead was 0.294 µs per lookup in a tight loop. This excludes rendering and adds no evaluation barrier. The observed native trace is separate from the Python request, so fallback cases are visible.

Against the exact release on moderate Full HD, the integrated warmed median delta was -28.149 ms (4/4 blocks favored the candidate, range -33.465 to -16.277). First-frame median delta was -54.121 ms. The warmed median delta from the prior narrow policy was +6.441 ms. The candidate retains the previously qualified route for opt-in use.

In the one sparse Full HD worker, integrated warmed delta was +34.643 ms versus release, and the host-only and prior modes were also slower (+38.760 and +20.501 ms). The integrated path used the expected radix fallback. These samples show a downside in the observed benchmark without isolating a new selector cost, and do not clear broad fallback nonregression.

### Comparison process memory

- `active`: max 477.1 MiB across comparison samples.
- `peak`: max 4,598.7 MiB across comparison samples.
- `cache`: max 4,546.2 MiB across comparison samples.
- `rss`: max 259.4 MiB across comparison samples.

The allocator and RSS observations include all compared modes in each worker. Phase 150 provides isolated allocator measurements for reserve transitions.
