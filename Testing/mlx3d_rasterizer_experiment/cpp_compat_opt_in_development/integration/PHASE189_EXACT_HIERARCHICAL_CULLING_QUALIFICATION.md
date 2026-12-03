# Phase 189 exact hierarchical culling qualification

The experimental path filters only when a useful fraction of the scene is rejected. The equality workload verifies stable ordering through tied depths. A support fixture tests anisotropic offscreen-centered Gaussians, near-plane crossings, and tile boundaries. The matrix includes the lateral and fully visible fallback cases, mixed resolution, moving cameras, normal replacements, and reconstructed scenes. Total includes hierarchy construction, mask materialization, compaction, subset updates, and synchronized renders.

| Fixture | Hierarchy minus Phase 155 ms | Hierarchy minus frozen release ms | Applied frames |
|---|---:|---:|---:|
| behind | +102.46 (+57.57 to +147.34) | -1896.07 (-3949.39 to +157.25) | 12 |
| lateral | +54.88 (+34.32 to +75.45) | +36.56 (+1.30 to +71.83) | 0 |
| visible | +59.35 (+2.07 to +116.64) | +67.47 (-16.99 to +151.93) | 0 |
| ties | +15.50 (-6.00 to +37.00) | +12.85 (-5.87 to +31.57) | 12 |
| support | +26.15 (+9.64 to +42.65) | +32.35 (+26.01 to +38.69) | 12 |
| fern | +17.60 (+7.13 to +28.06) | +11.62 (-10.49 to +33.72) | 0 |
| bonsai | +21.99 (-30.07 to +74.04) | +32.66 (+32.06 to +33.26) | 0 |

All 168 RGB comparisons matched bitwise and active projected duplicate counts matched. Capacity and memory measurements are recorded per mode. Scene population and image budgets are enforced before processing; duplicate growth limits were independently tested in Phase 185.

## Decision

Exactness qualified. Reject renderer integration for the measured path. The behind-camera fixture applied culling on all 12 frames, yet its six-frame total was 57.57 ms and 147.34 ms slower than Phase 155 in the two blocks after construction and filtering. Bonsai and Fern used fallback in every frame. The prototype demonstrates stable exact culling and its full cost without establishing a practical end-to-end gain.

The evidence audit verified 6 fresh GPU workers and 0 reused workers. The highest admitted GPU reading was 0% and the lowest free memory at admission was 64%. Each worker required two consecutive readings at or below 35% at least two seconds apart. The source and dependency hashes are recorded in the machine-readable audit.

[Verified audit](qualification_evidence/phase189/phase189_culling_1_audit.json).
