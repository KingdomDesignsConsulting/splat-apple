# Phase 383 projection reuse qualification

**Exact recovery passed. The full training-step cost gate failed.** Keep projection reuse experimental. The Kitchen active update saved 1.29% by median paired ratio against the predeclared 2% minimum. Room's active update and both ordinary cases passed their respective limits.

The native run used frozen source `e67fb20059ca260f344c738e2613f0a968c1b554` on Apple M4, macOS 26.7.3, CPython 3.13.15, MLX/MLX-Metal 0.32.4 and MLX3D 0.3.0. The qualification specialist rehashed all 63 source-manifest entries and verified their GitHub blobs at that commit. [Frozen contract and reproduction](PHASE383_PROJECTION_QUALIFICATION_CONTRACT.md)

## Room cold recovery

Four fresh processes ran the v4 control, uninterrupted fork, fork prefix through step 237 and cold fork restore through step 241. Independent CPU readback reopened all four checkpoint envelopes and compared all 19 fields, headers and complete endpoint bytes. The uninterrupted fork and cold continuation matched the v4 control and retained Phase 380 endpoint. Exposures and both edit events agreed. Corrected preview RGB digests matched. The three endpoint trajectories matched the worker's loss, RGB and five gradient digests at steps 238–241.

The resumed process took the directional pullback on `train-0134` at step 238, selecting three rows and charging three interactions and 7,518 replay visits. Its next three updates were ordinary. At step 240, it cloned 87, split 41 and pruned 128, ending at 4,096 Gaussians. The control and fork each logged 52 active updates across the complete Room trajectory.

| Room artifact | SHA-256 |
| --- | --- |
| Step-237 restart checkpoint | `03be89e0b5b31e8d54a58ec960f3a0570552d45ac6f669e9cff3f2fd310e4c25` |
| Shared step-241 checkpoint | `f229bbb909e871aeb52d88e26f44eb57693bac8f87a21772f41330a425f15518` |
| Shared corrected float32 preview | `ea1cd465e944953390186272e0908f98a631dc7397d23602920ceb0d34b5f108` |

## Paired full training-step cost

Twelve alternating measured pairs per case followed two warm pairs. The stopwatch covered the original update and explicit evaluation of outputs and state. Fixture and session setup, checkpoint I/O, hashing and observers ran outside the stopwatch. Independent CPU readback recomputed medians, p90 and ratios from the individual timings and reopened all eight untimed timing checkpoints. The two Kitchen checkpoint pairs and seven signatures per update also matched the independent Phase 382 artifact readback.

| Scene | Route | Camera | v4 / fork median ms | v4 / fork p90 ms | Median paired ratio | Paired p90 | Gate |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| Kitchen | active | `train-0049` | 79.803 / 79.137 | 81.064 / 80.347 | 0.98706× | 1.01278× | Fail |
| Kitchen | ordinary | `train-0000` | 82.277 / 82.040 | 83.539 / 83.146 | 1.00121× | 1.00894× | Pass |
| Room | active | `train-0138` | 22.679 / 21.849 | 22.782 / 22.708 | 0.97896× | 1.00804× | Pass |
| Room | ordinary | `train-0168` | 19.120 / 18.922 | 19.551 / 19.374 | 0.99202× | 1.01359× | Pass |

The median ratio limits were 0.98 active and 1.02 ordinary in each scene. This screen covers the authenticated first two training states on each scene. The p90 paired ratios exceeded 1.0 in all four cases. Full-trajectory elapsed time and time to quality require separately controlled measurements.

## Admission and evidence

Six fresh workers finished in one 161.05-second lease with six busy samples and zero reused workers. Admission readings were at most 15%, separated by at least 2.12 seconds. Free memory was at least 65% at admission and 61% at in-worker samples. Maximum sampled MLX live-plus-cache was 2,245,810,153 bytes in recovery and 577,268,764 bytes in timing. The numerical run used prepared training input only.

| Worker | Admission readings (%) | Free memory | Report SHA-256 | Log SHA-256 |
| --- | --- | ---: | --- | --- |
| v4-full | 15, 8 | 66% | `6849074e49bec6e15615ff1940996840053f7b1263137b1c4d5caf73bdcf5c64` | `15af0678a7330907a35a75bd406095d7a37451f44a544c013050f727e28923ae` |
| fork-full | 9, 10 | 66% | `4fdb16fbac4d436cf685ae30d5266370052a364c102b1dde7c166382e0669b99` | `113171612613d33e3346334ce2bef9ecb18e8c9f55e014104e5e82a0600d38be` |
| fork-prefix | 15, 8 | 65% | `b8fdc6d0d2278685da565e303a96e1df2164b04e4929b4e97775b3c35daa31b3` | `8933affa0249bfde1db744d914eb115b13b4debe9e379f6518bf6d823476f176` |
| fork-resume | 9, 9 | 65% | `c795a9179bdeb2faf96c41c23c7ceccc2bc811f460dbb8f777f2d683de90b48f` | `a9a33e529bcc2ce92dc693478caa47155ee634de67bdd2fc0cb28c380a77dc2d` |
| kitchen | 15, 10 | 65% | `2d2bf64bcb01f3b65120d0838541a93d72d76302c6b78d771ab7607b8b4fd2f1` | `fe59e357e8860210ba85b5bcf2cd919aac5a2d6ba0d658041d2fa069b37e9ea9` |
| room | 0, 10 | 65% | `1f1b7f6dc02a6277979cefe4993882b073251f877a130287526ad66562684640` | `d654664dd94f3613bcdb290d317c8b7c08f13ee0300d151a1ab33b5dff1bb64a` |

| Private evidence | SHA-256 |
| --- | --- |
| Supervisor report | `a889d2db6d83c5fc9f45b0c70b6bcf5885855575fddf21c1285cc09ea983498f` |
| Source manifest | `ef4f7330c977fb60200c22909d2f4535e8867600dc3867f5995f0af472df5946` |
| Frozen wheel manifest | `3e1c62a4cb6c69e84db877b446644b01cb79286f4240422dd6dc1d4d175005c9` |
| Installed dependency inventory | `c4ed4b3acba61a083a5a23fbd9388f1ccbdd44579c7b951506393115f4e730fa` |

**Decision and next action.** Retain the directional v4 control and the existing renderer selection. The earlier two-scene compaction decision still stands. Profile the Kitchen v4 complete step to choose the next performance experiment, with preparation and graph time distinguished from loss, projection and raster/backward costs. Revisit projection reuse only if a new mechanism or workload shows a credible complete-step benefit. Wider qualification and release review remain separate gates.

[Workflow handoff](../phase321/APPLE_SILICON_WORKFLOW_HANDOFF.md) · [Chronological ledger](../phase321/EXPERIMENT_LEDGER.md) · [Renderer compaction result](PHASE373_COMPACTION_COST_RESULTS.md)
