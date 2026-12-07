# Phase 237 real-scene target-cache timing

The cache and frozen Phase 230 input tensors matched exactly in each pair. Both backends use the same renderer, original checkpoint semantics, Adam and evaluator. The cache retains at most 48 MiB of target inputs and moments. Time includes cache construction and the same quality evaluations.

| Scene | Mode | Steps | Initial held dB | Final held dB | Held SSIM | Train dB | Held loss | Elapsed s | Warm ms | Peak MiB | Final population |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| fern | frozen | 600 | 5.254 | 23.237 | 0.7957 | 23.489 | 0.0760 | 8.38 | 10.36 | 56.31 | 4096 |
| fern | cache | 600 | 5.254 | 23.238 | 0.7957 | 23.489 | 0.0760 | 7.21 | 8.38 | 64.56 | 4096 |
| bonsai | cache | 600 | 10.037 | 12.807 | 0.3659 | 17.759 | 0.2755 | 9.39 | 11.63 | 72.02 | 4096 |
| bonsai | frozen | 600 | 10.037 | 12.795 | 0.3649 | 17.768 | 0.2761 | 10.49 | 13.57 | 63.80 | 4096 |

The cache remains a separate loss experiment. The dynamic session and its installed wheel use the Phase 230 objective established in their own qualification.

[Audited evidence](qualification_evidence/phase231_260/phase237_scene_cache_1_audited.json)
