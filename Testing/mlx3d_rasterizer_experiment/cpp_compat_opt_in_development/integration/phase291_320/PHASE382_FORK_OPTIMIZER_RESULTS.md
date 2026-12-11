# Phase 382 projection reuse optimizer equivalence

One fresh Apple M4 worker compared the unmodified v4 directional session with the isolated Phase 381 projection fork using two actual Adam updates on the authenticated Kitchen training fixture. Both sessions used the same initialization, optimizer and camera order. Independent CPU readback reopened the saved NumPy outputs and all four checkpoint envelopes, checked the frozen fixture and wheel manifests, and rehashed all 49 recorded source and evidence inputs against local `3aa72d211b5b12f90c79f840de0d5f48b6c1acfa`. The 11 changed blobs match GitHub `86518ec2b9a300fce35dbdeea14f13a71bde53c2`.

| Step | Training view | Directional rows in worker trace | Loss | Shared checkpoint SHA-256 |
| --- | --- | --- | --- | --- |
| 1 | `train-0049` | 713 | 0.20402222871780396 | `fc0588ccf6fbda114477078558137b0611007974ab0bd1498511cd5f4c7be63e` |
| 2 | `train-0000` | None | 0.19154813885688782 | `9c200dee1c184c22b7b3efb012ad2d93e821518106f2fc76597d177dd53a4c6b` |

At both steps, independently reopened loss, RGB, all five gradients, all 19 decoded checkpoint tensors and complete checkpoint bytes matched exactly. Readback verified populated Adam moments and that every parameter and moment group changed between the two updates. Activation comes from the authenticated worker trace. The worker reported two prepared training-frame reads and zero raw, development or final reads.

The machine-wide lease covered the worker. Two 0% admission samples were 2.14 seconds apart against the 15% ceiling. Admission free memory was 59%, with 56% at the endpoint. Endpoint MLX live-plus-cache was 592,753,132 bytes.

| Private evidence | SHA-256 |
| --- | --- |
| Supervisor report | `b770b5e4a7043a648fa7de37cddfd1d9e67794d8452403b2a10f534aa75c9325` |
| Worker report | `be1db3fbb316633b32fd78bbcfcd4bd75c56096d80f407717a3ef88039a55cdc` |
| Worker log | `fed047df4172173af828a8497913cff7c018043262f0256f6a1e3008b66874e2` |
| Native outputs | `f812099eb24a086cef05d8ddf7c5a6c0ab8c74c3de8f3b2ecb81da6dc71ae7ef` |

**Decision.** Phase 382 passes its two-update exactness contract. Projection reuse remains experimental. Next, qualify cold restart with directional activation and a population edit, then measure paired synchronized full training updates on Kitchen and Room.

[Run contract](PHASE382_FORK_OPTIMIZER_CONTRACT.md) · [Room recovery](PHASE380_DIRECTIONAL_ROOM_RESTART_RESULTS.md) · [Isolated projection reuse](PHASE381_PROJECTION_FORK_RESULTS.md)
