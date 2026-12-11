# Phase 398 · Refreshed compact-loss stage attribution

**Exactness passed in both scenes. The leading diagnostic depends on the scene.** Kitchen ordinary favors raster backward, while Kitchen active is effectively tied. The loss and its image gradient lead both Room states.

| Scene | State | Complete median / p90 | Loss and image VJP median / p90 | Raster backward median / p90 |
| --- | --- | ---: | ---: | ---: |
| Kitchen | Active | 74.194 / 78.413 ms | 30.652 / 30.923 ms | 30.671 / 31.190 ms |
| Kitchen | Ordinary | 76.569 / 77.287 ms | 30.572 / 31.160 ms | 35.069 / 35.816 ms |
| Room | Active | 25.574 / 27.528 ms | 9.607 / 10.929 ms | 5.336 / 5.944 ms |
| Room | Ordinary | 17.055 / 17.441 ms | 9.532 / 9.672 ms | 3.590 / 3.801 ms |

The frozen median ranking routes Kitchen to raster backward because both modes qualify. Its active stage gap is only 0.020 ms and the diagnostic p90 values overlap. Kitchen ordinary provides the stronger reason to split that span. Room instead routes to the loss and its image VJP. These are independently fenced, overlapping diagnostics. The observations support choosing the next profiling question and establish no historical speed ratio.

The two scene supervisors each used two warm repeats plus 12 synchronized, uninstrumented complete steps and five independently fenced diagnostics per state. Independent readbacks checked 75 source identities per scene, all four detached image cotangents, exact optimizer and full checkpoint state, and all recorded timing distributions. Kitchen was admitted at 12% / 14% GPU load. Room admitted at 13% / 14% after four busy readings. Each owner closed before the following slot. No raw, development or final pixels were opened.

| Private receipt | SHA-256 |
| --- | --- |
| Kitchen native supervisor | `9507851baa4b003ead7a65cfc522c37ec98e0a6cc173952e4e311c601d5fd2f6` |
| Kitchen independent readback | `4fdabf84dcb93343830fed7a222e8fa1e81b9eadd5d36dc411a326983e3e72e5` |
| Room native supervisor | `f1eaaf60f8aaeac2b9f3bf1996b0e09c288ce05b0a4f28dd79d3596e14a96504` |
| Room independent readback | `9848b43004124dccfc5086e52e66af7ce22f9eaa72dd219faeffc5edad1770df` |

For Kitchen, attribute the existing deterministic backward span to factors, per-tile partials, sort and ordered reduction before selecting an optimization. For Room, continue isolated loss investigation only when it changes a different mechanism than the direct RGB repack. Keep the qualified compact route.

[Contract](PHASE398_COMPACT_LOSS_PROFILE_CONTRACT.md) · [Direct RGB cost disposition](PHASE395_DIRECT_RGB_PULLBACK_RESULTS.md)
