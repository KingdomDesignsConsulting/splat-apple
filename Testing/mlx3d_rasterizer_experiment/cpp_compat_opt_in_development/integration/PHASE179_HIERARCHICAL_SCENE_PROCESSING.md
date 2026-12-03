# Phase 179 hierarchical scene processing

**Prototype.** Stable z-ordered chunks use conservative center-depth AABBs with FP32 margin. Entire nodes are rejected only when their maximum possible center depth is strictly behind the native near plane. The test checks every proposed rejection against actual native depths. The reported lower-bound storage counts compact order and node fields, and excludes Python object overhead.

| Scene | Median build ms | Median traversal ms | Median nodes | Median lower-bound bytes | Median rejected / native behind |
|---|---:|---:|---:|---:|---:|
| bonsai | 239.319 | 14.559 | 1,023 | 867,372 | 0 / 2,129 |
| fern | 7.924 | 0.939 | 63 | 42,884 | 0 / 0 |
| offscreen | 627.179 | 6.991 | 2,047 | 2,081,880 | 375,000 / 375,000 |
| visible | 453.465 | 29.219 | 2,047 | 1,481,880 | 0 / 0 |
| dense | 648.635 | 27.816 | 2,047 | 2,081,880 | 0 / 0 |
| boundaries | 2.373 | 0.308 | 15 | 16,984 | 0 / 3 |

Construction sorts the full scene and checks node bounds. Build or invalidate when the scene or spatial coordinates change. Traverse with the current camera and retain original indices. The prototype does not feed a compacted scene to the renderer and therefore claims no end-to-end savings. GPU-resident traversal and bounded chunk residency should follow evidence of useful rejection across larger reconstructions.
