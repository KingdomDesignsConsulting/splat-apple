# Phase 157 integration overhead

**Not reproduced in the fresh-process screen.** The retained mixed-mode direct comparison measured +6.441 ms warmed versus the prior narrow policy. The new comparison used the same adapter identities, four fresh process blocks, and two ablations. `reserve_off` disables the guard; these frame sequences never replace a scene. `release_camera` changes only camera preparation to the frozen release implementation on the integrated renderer. It intentionally preserves the release validation semantics.

| Mode | First ms | Warm ms | First paired Δ ms | Warm paired Δ ms |
|---|---:|---:|---:|---:|
| prior | 327.500 | 296.313 | +0.000 (+0.000 to +0.000) | +0.000 (+0.000 to +0.000) |
| integrated | 325.853 | 295.216 | -2.981 (-17.370 to -1.269) | -0.337 (-2.336 to +3.407) |
| reserve_off | 338.247 | 293.924 | +3.234 (-15.812 to +28.915) | -0.122 (-24.384 to +1.192) |
| release_camera | 331.527 | 299.168 | +11.684 (-4.581 to +16.481) | +0.916 (-2.405 to +2.809) |

Integrated warmed block deltas were +3.407, -1.381, -2.336, +0.708 ms versus the prior mode. All 16 workers took scatter512. The median timed camera preparation was 0.155 ms integrated, 0.151 ms prior, and 1.365 ms using the frozen release check. Reserve-off run times varied despite the guard having no opportunity to fire. Extra synchronization, temperature, and driver state cannot be separated from these samples. Reserve rollback and validation remain in the runtime.
