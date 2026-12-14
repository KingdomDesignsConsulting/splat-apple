# Phases 417–418 · Different training bottlenecks on Kitchen and Room

[Method and commands](PHASE417_418_FIXED_FILTER_PROFILE_CONTRACT.md) at 2d3e116c565bd1c6ef20bc0610587e8a816485b6. Checkout M4 24 GiB, macOS 26.7.3 arm64, Python 3.13.15, MLX and MLX-Metal 0.32.4, MLX3D 0.3.0. Both authenticated Phase 383 states per scene matched all seven signed outputs, detached cotangents, 19 state fields and complete post-update checkpoints. Each scene recorded 42 subgroup calls, 56 ordered axis pairs and 84 allocator checks. Independent readback reproduced the routing. No held-out reads.

Median / p90 milliseconds. Twelve complete samples and five fenced diagnostics per state. Timers overlap. No paired improvement estimate.

| Camera | Full step | Loss and image gradient | Raster backward | Eligible leader |
| --- | ---: | ---: | ---: | --- |
| train-0049 active | 53.185 / 55.424 | 17.336 / 18.241 | 23.719 / 23.913 | raster_backward |
| train-0000 ordinary | 56.542 / 60.663 | 17.353 / 19.481 | 26.479 / 26.937 | raster_backward |
| train-0138 active | 23.612 / 25.406 | 7.946 / 8.758 | 7.125 / 7.423 | loss_and_image_vjp |
| train-0168 ordinary | 17.207 / 19.482 | 8.063 / 8.820 | 4.848 / 5.141 | loss_and_image_vjp |

Private preflights 090803 SHA-256 f49003c24561ff9a8251ba2eddf33344db2b8f56f02e28dd497b606366cbcc12 and 69e77b5a75b14b8e4b8140e41bc8013b46ad393d92be7fbbd908e872a5637641. Independent audits 12a19a83cc469ec10e81a10b5cce7c0dbe0c3aeecf7f60530d03e95ba58dd2ef and ef76a97377c675e04dc96258277991d604e827bf92c63dceaf93aeca824933f9.

First Room admission phase418-room-20261214-090904.json incomplete after 9/26/19/16/19/9/22/9/18/0/21/8. Zero workers, owner closed. Supervisor SHA-256 0cdebbb84a65511d07262de269aa2a3794251148a5e5b9d24198d23b9ff45956, log e79f2a71f60550e6f455d2b9ad97d0a12f5ebe753d962940a7669dc2e8d8517d. Fresh paths for the successful retry.

### phase417-kitchen-20261214-090904.json

91 source entries, 1 fresh worker(s), 0 reused. GPU readings in order by worker (%) 21/9/11. Free memory at admission (%) 60. Minimum observed free 57%. Sampled active plus cache maximum 656121328 bytes. Lease closed.

| Private record | SHA-256 |
| --- | --- |
| Supervisor | 48be5366270cd297237300dc06a07c3ad0ad35a700f8a7dc7cc4cf9d6c856042 |
| Commands | 2a9bb06c34af421fd5a69e4f03dc083343512553f58d35944e1fd4d3c452f6e8 |
| Log | ca6ae615d2bb6f72c4062652b1b9169b7621ad3175e82b27cb8b046b5ef09842 |
| Manifest | b32344c0a35963211537a3f2586f99491607242f4da2eefab8e4170980929274 |
| Runtime | c4ed4b3acba61a083a5a23fbd9388f1ccbdd44579c7b951506393115f4e730fa |

### phase418-room-20261214-091147.json

91 source entries, 1 fresh worker(s), 0 reused. GPU readings in order by worker (%) 14/9. Free memory at admission (%) 59. Minimum observed free 59%. Sampled active plus cache maximum 143061174 bytes. Lease closed.

| Private record | SHA-256 |
| --- | --- |
| Supervisor | e65db4eb9c221f433305f2e2f008f52d9434ba72c83e055b9bdc3817f0120bc8 |
| Commands | c7eea68a5c6f0f11272d4222fe9a1f2b4f4b92977afbe8deac14ca17b5112437 |
| Log | 3e583c7212bccb4710e39e8d15fe771e9d2b8e6874c74923f6b37a57b33f07c6 |
| Manifest | 005604e359c4f021f9cee6e03b29f6078ab08a04ca98268b0f14a9f4b51d119f |
| Runtime | c4ed4b3acba61a083a5a23fbd9388f1ccbdd44579c7b951506393115f4e730fa |

## Decisions

- 417 · PASS. Split Kitchen raster backward into its measured substages.
- 418 · PASS. Keep the loss and image gradient as the leading Room target. Require a Room regression check on any Kitchen change.
