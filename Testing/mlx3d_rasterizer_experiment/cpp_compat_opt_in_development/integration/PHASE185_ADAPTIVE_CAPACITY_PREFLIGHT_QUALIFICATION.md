# Phase 185 adaptive capacity preflight qualification

The opt-in policy checks the exact projected count, reserve growth, signed indexing, and caller-selected work limits before expansion. It sums bounded groups in native integer width and widens the partials for the exact 64-bit total. This avoids creating one wide count per Gaussian. The qualification scope covers an attested M4 QHD replacement with automatic sorting, range and sizing and an existing radix reserve. Explicit modes and frames outside the eligibility guard follow the normal renderer. The separate work-budget option can still reject over-budget frames.

| Adaptive minus baseline | First-frame delta ms | Warm median delta ms | 25-frame total delta ms |
|---|---:|---:|---:|
| phase155 | -343.68 (-788.98 to -93.06) | +53.12 (+0.25 to +185.95) | +1288.60 (-820.45 to +3487.84) |
| phase182 | +179.29 (-12.16 to +483.73) | +63.91 (-1.58 to +224.28) | +2027.52 (+74.49 to +6143.51) |

Exact-count planning overhead, shown as median and full range in milliseconds, was 4.543 (4.271 to 247.252) for adaptive and 4.126 (4.050 to 4.224) for phase182.

200 bitwise RGB comparisons passed at matched native work, plus the exact recovery render. Recovery covered scene, camera, sort budget, allocation.

The adaptive candidate passed the original 65 API contracts under the existing contract harness. Rejected scene and camera inputs, explicit work limits, and an injected allocation failure preserved the pending transition and original reserve. The recovered frame issued one radix sort and matched the ordinary adaptive RGB. The experiment deliberately avoided physical memory exhaustion.

## Decision

Correctness and recovery qualified within the tested scope. Reject the bounded-partial reduction as a performance replacement. It was 343.68 ms faster than Phase 155 at the paired first-frame median, with four favorable seeds, but cost 1,288.60 ms at frame 25. It also cost 2,027.52 ms at frame 25 versus exact Phase 182, with all four seeds unfavorable. Preserve the safety prototype and use exact Phase 182 for the reconstructed-scene comparison.

The evidence audit verified 14 fresh GPU workers and 0 reused workers. The highest admitted GPU reading was 12% and the lowest free memory at admission was 57%. Each worker required two consecutive readings at or below 35% at least two seconds apart. The source and dependency hashes are recorded in the machine-readable audit.

[Verified audit](qualification_evidence/phase185/phase185_adaptive_1_audit.json).
