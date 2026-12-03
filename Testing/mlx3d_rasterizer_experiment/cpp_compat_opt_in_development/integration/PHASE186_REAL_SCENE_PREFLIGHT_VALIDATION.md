# Phase 186 reconstructed-scene preflight validation

Both registered scenes were loaded from checksum-verified local Gaussian exports. The preflight comparison used exact Phase 182 after Phase 185's bounded reduction failed to improve the 25-frame totals. The two replay blocks alternate scenes from both starting orders, use six registered views per visit, and include 540p, Full HD, and QHD renders. All scene replacements use the ordinary API, with retained allocator cache and normal native sizing.

| Block | Renderer | Retry frames | Preflight frames | Preflights already fitting | Render total ms | Warm median ms |
|---:|---|---:|---:|---:|---:|---:|
| 0 | release | 10 | 0 | 0 | 1239.48 | 41.39 |
| 0 | phase155 | 10 | 0 | 0 | 1223.38 | 41.98 |
| 0 | preflight | 10 | 1 | 1 | 1172.67 | 37.00 |
| 1 | preflight | 9 | 2 | 2 | 1290.63 | 43.31 |
| 1 | phase155 | 9 | 0 | 0 | 1187.26 | 36.05 |
| 1 | release | 9 | 0 | 0 | 1257.41 | 38.38 |

All 96 RGB comparisons matched bitwise. Bonsai has 206,613 Gaussians and Fern has 10,091. The 123 local final exports inspected in the two results directories reached a maximum of 206,613 Gaussians. The repository contains the hashes and replay identities. Scene exports stay local.

## Decision

Keep the Phase 182 guard scoped to the qualified synthetic dense transition. All three renderer modes retried on the same 19 replay frame identities. Three Bonsai replacement retries started from about 1.44 million slots, below the radix guard, and the other 16 retries occurred after the first frame. The three activated Fern preflights already fit and avoided no retry. The candidate changed total render time by −50.71 ms and +103.37 ms versus Phase 155 across the two blocks. These replays establish real retry cases outside the existing policy and support no broader integration.

The evidence audit verified 6 fresh GPU workers and 0 reused workers. The highest admitted GPU reading was 0% and the lowest free memory at admission was 64%. Each worker required two consecutive readings at or below 35% at least two seconds apart. The source and dependency hashes are recorded in the machine-readable audit.

[Verified audit](qualification_evidence/phase186/phase186_replay_1_audit.json).
