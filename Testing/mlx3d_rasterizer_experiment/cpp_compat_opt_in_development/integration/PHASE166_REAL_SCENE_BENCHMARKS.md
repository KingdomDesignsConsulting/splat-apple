# Phase 166 reconstructed-scene benchmarks

**Completed for two verified local assets.** Bonsai is the 206,613-Gaussian local Mip-NeRF 360 export linked to the capacity8 run; Fern is the 10,091-Gaussian local LLFF export linked to the projection-analytic run. Bonsai uses the exact scale and printed centroid from the matching training log. Fern uses native coordinates. Both use registered COLMAP views, training-style centered intrinsics and resolution scaling. Fern's simple radial calibration is used in the project's pinhole approximation. Five neighboring registered views and one distant index are exercised in opposite orders by separate blocks. These are registered-view runs at 16:9 and do not establish visual equivalence to COLMAP or an external renderer. No third provenance-matched trained asset was established.

| Workload | Resolution | Phase 155 first ms | Release / Phase 155 warm ms | Phase 155 p95 ms | Phase 155 FPS | Paired Δ ms (range) |
|---|---|---:|---:|---:|---:|---:|
| bonsai | 1280x720 | 57.340 | 33.117 / 32.004 | 34.049 | 31.2 | -1.205 (-1.631 to -0.779) |
| bonsai | 1920x1080 | 105.582 | 51.790 / 51.351 | 75.628 | 19.5 | -0.276 (-0.295 to -0.258) |
| bonsai | 2560x1440 | 151.527 | 80.098 / 77.386 | 111.933 | 12.9 | -2.229 (-3.544 to -0.915) |
| bonsai | 640x360 | 28.411 | 17.653 / 17.478 | 19.083 | 57.2 | -0.158 (-0.275 to -0.041) |
| fern | 1280x720 | 20.376 | 14.059 / 13.321 | 13.682 | 75.1 | -0.568 (-0.781 to -0.355) |
| fern | 1920x1080 | 45.206 | 27.345 / 26.514 | 27.071 | 37.7 | -0.944 (-1.206 to -0.682) |
| fern | 2560x1440 | 74.065 | 41.018 / 40.406 | 42.399 | 24.7 | -0.167 (-0.735 to +0.400) |
| fern | 640x360 | 17.022 | 6.041 / 5.258 | 5.600 | 190.2 | -0.878 (-0.894 to -0.862) |

| Workload | Mode | Peak MLX MiB | Max live MiB | Max cache MiB | Max RSS MiB | Max sorted slots |
|---|---|---:|---:|---:|---:|---:|
| bonsai | release | 558.5 | 61.2 | 1672.4 | 302.5 | 7,297,379 |
| bonsai | phase155 | 558.5 | 61.2 | 1672.4 | 303.0 | 7,297,379 |
| fern | release | 103.8 | 43.2 | 165.9 | 266.5 | 1,444,295 |
| fern | phase155 | 103.8 | 43.2 | 166.0 | 263.6 | 1,444,295 |

All 128 cross-renderer pairs passed. Asset load and renderer construction, raw capacity, and route probes are in the machine-readable report. The scene manifest records asset identities and camera IDs. Full tile occupancy and per-view hardware counters were unavailable. Scene binaries remain local.
