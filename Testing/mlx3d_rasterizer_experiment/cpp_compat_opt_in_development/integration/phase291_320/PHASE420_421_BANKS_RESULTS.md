# Phases 420–421 · Two-bank tile reduction

[Locked contract](PHASE420_422_TWO_BANK_CONTRACT.md). The Phase 420 source at 9975db7d3f8e05b6d06c130a96e416e21247ab29 alternated two banks of 8 × 17 float subtotals. One barrier per slot instead of two. The following iteration barrier separates each reader from the next reuse. Total scratch 1,088 bytes. The CPU checks rejected a one-bank implementation and verified 3,096 slot visits. All four rotations of 1,548 × 17 partials matched bitwise on M4. Clamped, dead and live cases and the signed cancellation witness passed.

Phase 421 at ef8261a711780b130ac1460563eabe9c4f5b1b0b compared the new kernel with Phase 401, both using Phase 409 loss. Both Kitchen states matched all tile inputs, plans, partials, seven signed outputs, 19 checkpoint fields and whole files. Both passed the opportunity gate. Two warm and 12 measured pairs per case.

| Scene and state | Control ms | Candidate ms | Median paired ratio | Cost gate |\n| --- | ---: | ---: | ---: | --- |\n| kitchen active | 54.504 | 52.753 | 0.968279 | True |
| kitchen ordinary | 53.717 | 52.907 | 0.993699 | False |

The ordinary case improved only 0.63% against a required 2%. Do not pool states. No Room timing or deployment inference. Independent audit hashes 7f948b573f6aa2ba827e6163cc1534fc25656eec9607b25c2e10c04c066fea16 and eb44053eb6c24f0bf2e84597d6dfa343c6ba588a22c659d2d7ed7e6c45aa3a34.

| Private record | Receipt SHA-256 | Log SHA-256 | Script SHA-256 |
| --- | --- | --- | --- |
| phase420-two-bank-cpu-20261214-091825.json | 6ac027d1f68f51530a3ed98649f47ae975a8d88df9652b50e6749bea16483b2b | 53ed8991cde590d699d8017e0a2d063e2e70d3b5d9bddd72444aa804f7998de9 | 93bc0d1578b08a2c32fac18f516eecaf14e41aae0ac49f3f393b145c4420fa40 |
| phase421-two-bank-cpu-20261214-092130.json | 1bf6ebe45ac627b5338df617879370224c939242d66196f57ebbb4bb56c8bbc4 | a884e260c987c85e26524d6a9746ec738b272747a1f973521a1569408a3112cc | 230abb26afa762b1925e166483a63ef645107402ed6bb6e8d0ff64f30a04726e |

### phase420-two-bank-20261214-091945.json

100 source entries, 1 fresh worker(s), 0 reused. GPU readings in order by worker (%) 22/19/19/20/19/9/12. Free memory at admission (%) 60. Minimum observed free 60%. Sampled active plus cache maximum 505620 bytes. Lease closed.

| Private record | SHA-256 |
| --- | --- |
| Supervisor | 01e8553d91ee9132c01d950c56d8003062073cd7a06f0c0c83c893c3504e4321 |
| Commands | 7b38fee63eddad6ac11a2913943e1201b1d065cf4c6ad7177bf4032b0db999d5 |
| Log | ca27fee12281855bc8861c2509850745425e6079c2610bda9584752ece7b57e8 |
| Manifest | 440917dba5e1e6a1d9a52e2d8f1a91aba22cc8ba4425c86a4a25ec4d08dbcb8b |
| Runtime | c4ed4b3acba61a083a5a23fbd9388f1ccbdd44579c7b951506393115f4e730fa |

### phase421-two-bank-20261214-092220.json

101 source entries, 1 fresh worker(s), 0 reused. GPU readings in order by worker (%) 12/11. Free memory at admission (%) 60. Minimum observed free 57%. Sampled active plus cache maximum 630590338 bytes. Lease closed.

| Private record | SHA-256 |
| --- | --- |
| Supervisor | 4b25628487e116ae0cae6ae6399f2982eacdbf058ca911754e8f542cd2c9bf54 |
| Commands | 144352287e6826e284cd82b76e947891440855611dc686a0364d6a04d0043229 |
| Log | 2c74ce3f5aa70d9414725804ae518c93bb531f5f1c09b687397986a4213c8333 |
| Manifest | d6a616fd0fa63ce5472e430c843a7fd81ddacae513a0f5d16cd6fae79b64ba66 |
| Runtime | c4ed4b3acba61a083a5a23fbd9388f1ccbdd44579c7b951506393115f4e730fa |

## Handoff · December 14, 2026

Five-phase review 417–421. The installed private dev414 control remains strongest in its tested scope. Kitchen routes to tile partials but the first synchronization change missed cost. Room remains loss-led. The successful Phase 418 and 419 retries followed zero-worker busy stops. Last verified measured worker at this decision was 421. No two-bank work queued.

Use experiment/m4-phase291-reconstruction-foundation at this record and the pinned source above. The prepared local checkout remains 3aa72d2 with verified overlays. Verify GitHub before replay. Private results/phase291-320 holds immutable commands, logs, manifests and outputs by run name. Recheck source and receipt hashes before using those files. CPU and native specialist execution were verified on M4 24 GiB, macOS 26.7.3 arm64, CPython 3.13.15, MLX and MLX-Metal 0.32.4 and MLX3D 0.3.0. The lead owns queue clearance. Follow [campaign safeguards](CAMPAIGN_417_450.md) including the single shared lease and 15% ceiling. No default, release or holdout changes.

First audit pair-order sensitivity without changing the gate. Then screen the fixed input adjoint on the original subgroup route. Run the CPU preflight in [Phase 423](PHASE423_FILTER_ADJOINT_CONTRACT.md) before native admission. Keep two-seed training clocks independent of these changes. The separate training geometry track cannot change the 14/15 Room decision.

## Decisions

- 420 · PASS. Synthetic full-array parity supported the Kitchen trial.
- 421 · COST FAIL. Reject the candidate. Withhold the planned Phase 422 Room trial. Keep Phase 401 subgroup tiles.
