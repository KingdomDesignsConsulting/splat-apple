# Phase 228 extended training stability and recovery

The exact candidate trained 900 steps on each scene with stable row order, repeated camera cycling and fixed population of 2,048. It injected a nonfinite update after each restore and verified exact parameter, Adam tensor and step rollback. Both the uninterrupted and restored sessions then ran the same next camera and target. They matched RGB bitwise and next-state tensors within tolerance. Training continued from the restored branch.

| Scene | Steps | Elapsed s | Early warm ms | Late warm ms | Max active MiB | Peak MiB | Max cache MiB | RSS MiB | Free at end % | Final held dB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| fern | 900 | 69.57 | 37.24 | 102.13 | 5.76 | 16.20 | 15.02 | 328.80 | 62 | 23.101 |
| bonsai | 900 | 96.77 | 88.85 | 86.42 | 5.41 | 16.88 | 17.66 | 314.67 | 62 | 14.291 |

| Scene | Checkpoint step | Bytes | Save ms | Load ms | Next-step max absolute error |
| --- | --- | --- | --- | --- | --- |
| fern | 300 | 348370 | 15.211 | 19.246 | 2.38e-07 |
| fern | 600 | 348370 | 19.359 | 9.613 | 2.38e-07 |
| bonsai | 300 | 348370 | 23.351 | 64.586 | 8.82e-06 |
| bonsai | 600 | 348370 | 19.178 | 14.123 | 3.91e-05 |

All four version-one round trips restored stored tensors and iteration exactly, and rejected a mismatched fixture identity. Camera continuation derives from the known order and step count. The run used deterministic sampling and fixed population. In-process recovery and numerical rollback are the qualified scope. The runner checked thermal and memory guards every 60 steps. Checkpoint timing reflects local storage.

[Audited sustained runs](qualification_evidence/phase201_230/phase228_recovery_1_audited.json) · [Raw per-step data](qualification_evidence/phase201_230/phase228_recovery_1.json)
