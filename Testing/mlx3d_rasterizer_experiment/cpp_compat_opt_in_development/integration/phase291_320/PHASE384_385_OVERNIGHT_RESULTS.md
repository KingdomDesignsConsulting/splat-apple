# Overnight closeout · Phases 384–385

All planned native jobs and independent readbacks completed. The retained Kitchen job used `25031a6cf80435006e7eb9956c8ed00737f48c39`. The installed smoke and conditional Room profile used `94da9d77fdca6b2fd974dbf035eb48938a4d1b3a`. The qualification review matched all 61 Kitchen source entries and all 80 unique continuation source entries to their GitHub blobs.

## Phase 384 · Training profile

| Scene and state | Complete step median / p90 (ms) | Loss + RGB VJP median / p90 (ms) | Raster backward median (ms) |
| --- | ---: | ---: | ---: |
| Kitchen active | 83.724 / 86.705 | 35.999 / 36.143 | 30.851 |
| Kitchen ordinary | 86.583 / 91.033 | 36.557 / 37.943 | 35.037 |
| Room active | 33.758 / 37.148 | 12.484 / 12.645 | 5.394 |
| Room ordinary | 18.966 / 20.783 | 11.810 / 12.450 | 3.904 |

Each case used 12 complete-step and five separate diagnostic measurements after two warmups per series. Independent readback recomputed the distributions and reopened all eight endpoint checkpoints from both series. Loss, RGB, all five gradients and optimizer state matched the authenticated Phase 383 control evidence. The detached loss image cotangent matched the actual training-step cotangent across all diagnostics. Stage timings overlap and explicit fences alter execution. Treat the ranking as a hypothesis for the next experiment, with synchronized complete-step timing as the performance gate. [Kitchen readback and routing](PHASE384_KITCHEN_V4_PROFILE_RESULTS.md)

**Performance decision.** Prioritize a bit-exact reduction in the existing L1/DSSIM loss and image VJP work. Examine the target-only and repeated Gaussian-window operations first. Phase 262’s earlier cache changed population trajectories and reduced Bonsai endpoint quality. A new candidate needs exact loss, image cotangent, all gradients, and checkpoint bytes on the four frozen Phase 384 states before a paired complete-step cost comparison. Recovery across an edit and sustained quality follow only if the screen passes. [Prior cache decision](../PHASE262_DYNAMIC_TARGET_CACHE_INTEGRATION.md)

## Phase 385 · Installed Room workflow

The fresh installed Phase 371 wheel consumed the authenticated Phase 383 projection-fork checkpoint at step 237 and ran the unmodified directional v4 suffix. The installed process witnessed the active `train-0134` update at step 238 (three rows, three interactions, 7,518 tile visits) and the population edit at 240 (87 clones, 41 splits, 128 prunes). All four step output receipts, all 19 endpoint tensors and the complete step-241 checkpoint matched the independent native v4 reference.

The separately admitted installed corrected preview reproduced the Phase 380 float RGB, PNG bytes and decoded RGB on `train-0138`. The installed CPU exporter produced a 4,096-vertex SH0 PLY with all five parameter fields bitwise identical to the checkpoint. Independent readback reopened the model, PNG, PLY and origin traces. All three installed commands resolved project modules to the pinned wheel. This validates the cross-route checkpoint handoff and installed resume, export and checkpoint preview for this fixture and camera.

| Artifact | SHA-256 |
| --- | --- |
| Retained step-237 fork prefix | `03be89e0b5b31e8d54a58ec960f3a0570552d45ac6f669e9cff3f2fd310e4c25` |
| Step-241 installed endpoint | `f229bbb909e871aeb52d88e26f44eb57693bac8f87a21772f41330a425f15518` |
| PLY export | `a2c8692f10792a0d61e85add4a8320a89ad8b4a3712ab7c237483a71496d07dc` |
| Corrected float RGB | `ea1cd465e944953390186272e0908f98a631dc7397d23602920ceb0d34b5f108` |
| Corrected PNG | `e91db8fb7c07a3e49f65943551aa7d04904b3cabfd9c09303df6904731997422` |
| Decoded RGB | `d0aabe2bc1b7ca0f3809295aa3f0b3fb7e55c0b68a2eb23cf9e4ca20238de372` |

## Resource and execution record

| Native job | Confirmed GPU utilization | Free memory at admission | Supervisor evidence |
| --- | --- | ---: | --- |
| Kitchen profile | 13%, 15% | 66% | `8a023b9763d3cf3cba70a86de96035f3e685f56eba97fa7897b71dd041b84a78` |
| Installed resume | 14%, 6% | 67% | `0f0380e71541e14f8d3ce41f62d84c211541bc4320cdeb80604a3c5f9887b12d` |
| Installed corrected preview | 7%, 6% | 68% | Same Phase 385 supervisor |
| Room profile | 7%, 9% | 67% | `c3edc053e43d71a4a1dfe8412df93643192b8724c5ecb4140003ec6df3d3baea` |

The four native workers used the serial shared lease, the 15% ceiling, and admission confirmations at least 2.12 seconds apart. The lowest sampled free memory was 64%. Installed resume and preview recorded the explicit 6 GiB cache limit at entry and exit with 238,870,402 and 13,137,814 bytes observed live plus cache at their endpoints. The original parent queue was interrupted before Phase 385 to extend the cache cap across installed preview. Its Kitchen worker completed and closed its lease independently. The continuation queue authenticated the Kitchen worker and completed the remaining three. Raw artifacts stay private. Queue SHA-256 `e3a5583f824e0a3142272dc33b6a411460b8168002f6ffbae3afc7b59c9632f6`. [Frozen contract and clean reproduction commands](PHASE384_385_OVERNIGHT_CONTRACT.md)

## Time-to-quality preparation

Use a new Room development protocol with the 251 registered training views, 15 original development views and 41 still-sealed final views. Keep the four unregistered training views outside training and evaluation. Verify the existing database/registered-map distinction, track backlinks, and the pinned CPU PyCOLMAP environment. Localize development images against the fixed registered map under the existing reprojection and coverage criteria with no map writes. Freeze camera conventions, initialization, seeds, order, metrics, snapshot cadence, and common step/time thresholds before comparison. Report per-view PSNR/SSIM, paired fixed-work and equal-time scores, and right-censored time to quality. Any future final scoring needs a separately frozen evaluator and a prospectively selected candidate. [Room metadata](phase325_room_metadata_split.json) · [Independent map readback](phase326_first_map_independent_readback.json) · [Development localization contract](PHASE326_ROOM_DEV_LOCALIZATION_CONTRACT.md) · [Portable Room provenance](phase358_room_provenance_independent.json)
