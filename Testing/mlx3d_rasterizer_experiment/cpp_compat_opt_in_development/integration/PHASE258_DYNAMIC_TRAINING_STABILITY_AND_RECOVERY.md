# Phase 258 dynamic stability and recovery

These workers each trained 840 steps, restored multiple checkpoints exactly, evaluated the same next camera on both continuations, compared RGB bitwise and compared float32 state within documented tolerances. Training then continued from the restored branch. Exact long-trajectory reproducibility was not asserted.

| Scene | Events | Cloned | Split parents | Pruned | Final population | Elapsed s | Peak MiB |
| --- | --- | --- | --- | --- | --- | --- | --- |
| fern | 7 | 2 | 894 | 547 | 4445 | 12.18 | 61.05 |
| bonsai | 7 | 227 | 669 | 603 | 4389 | 15.01 | 67.65 |

| Scene | Saved step | Checkpoint bytes | Save ms | Load ms | Next-state absolute delta |
| --- | --- | --- | --- | --- | --- |
| fern | 241 | 788591 | 2.99 | 1.01 | 4.768e-07 |
| fern | 481 | 806063 | 2.27 | 0.95 | 4.768e-07 |
| bonsai | 241 | 797997 | 2.70 | 1.00 | 1.183e-04 |
| bonsai | 481 | 803374 | 3.03 | 0.99 | 1.240e-05 |

Per-step RSS, cache and live GPU allocation, as well as periodic thermal and memory checks, are retained in the original workers. Unsupported dynamic or deterministic guarantees remain outside the release scope.

[Audited evidence](qualification_evidence/phase231_260/phase258_practical_1_audited.json)
