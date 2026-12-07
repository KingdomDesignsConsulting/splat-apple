# Phase 236 cached target DSSIM moments

The experiment calculates the two immutable target moments once per target object, while filtering the current image, its second moment and the image–target cross moment on every step. The separate cache is capped at 48 MiB including retained target arrays. It assumes immutable target objects for their cached lifetime.

Six shapes from 1×3 to 512×512 matched the frozen value and image-gradient contract. Maximum absolute differences were 0.000e+00 for objective value and 0.000e+00 for the gradient.

| Block | Frozen warm ms | Cache warm ms | Speed ratio | Frozen peak MiB | Cache peak MiB | Retained target MiB |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 11.75 | 9.06 | 1.297 | 57.88 | 50.79 | 6.75 |
| 2 | 11.85 | 9.01 | 1.316 | 57.55 | 50.24 | 6.75 |

Both order-balanced blocks improved. Retain for a measured real-scene follow-up; the dynamic candidate keeps the already qualified Phase 230 objective.

[Audited evidence](qualification_evidence/phase231_260/phase236_target_loss_1_audited.json)
