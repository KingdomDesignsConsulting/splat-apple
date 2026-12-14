# Phase 403 sustained Kitchen readback

Accepted for experimental packaging only. [Frozen matrix and reproduction](PHASE403_KITCHEN_SUSTAINED_TILES_CONTRACT.md) at 25c3c43d8bccb4ccae2da9f9670dac46f0b0ed5f. [First attempt](PHASE403_FIRST_ATTEMPT_READBACK.md) failed before training on the missing Path import, corrected at bc342452. Its receipt remains 74d3fd1f05b6cefbb2a49ab54a9643d10d5aac0c2507e49a7ac7c850cc855748.

P403-E independently checked the private supervisor f3e9a6954a14a45996b90266c2cf722fe9401e93a07f9975832397f5c93b8568 and six fresh workers with zero reuse. Supervisor log SHA-256 6250ceb86a5a8f116ca10695b1494cc70ed3c81d558fa14379b5cc44fb0f0bc4. Lead matched all 86 manifest sources against GitHub and the overlay. M4 24 GiB, macOS 26.7.3 arm64, Python 3.13.15, MLX and MLX-Metal 0.32.4, MLX3D 0.3.0. Six wheel hashes and runtime inventory c4ed4b3acba61a083a5a23fbd9388f1ccbdd44579c7b951506393115f4e730fa verified. Peak admission 12%, minimum boundary free memory 40%, maximum sampled active plus cache 6,451,631,965 bytes. Lease closed after serial workers and settling.

Prepared 4096-start Kitchen 640 × 480 seed 20402. Four step-119 prefixes and five step-600 endpoints matched Phase 376 bytes and 19 fields. Exact exposures, five edits, two wraps, directional and worklist traces, 18 selected loss/RGB/five-gradient samples and 16 overlapping cold samples. Separate preview matched frame hash, PNG and decoded pixels. No development or final reads.

| Order | Compact seconds | Tiles seconds | Ratio |
| --- | ---: | ---: | ---: |
| Compact then tiles | 52.137513 | 44.596445 | 0.855362 |
| Tiles then compact | 50.591319 | 44.825781 | 0.886037 |

Median 0.870699 passed 0.98. Ratio spread 1.035862 passed 1.10. Arm spreads 1.030562 and 1.005142 passed 1.15. The instrumented clock excludes prefix serialization and hashing, cold continuation and preview. This single trajectory supports a 12.93% reduction on that clock. Installed behavior and time to quality remain separate gates.

The initial CPU audit assumed preview samples had a training point key. Corrected private audit 8d291b3c6974c0d5dfa4837ccd51915b1e62f47efb909c74b089f1891650304c passed without replaying GPU work. Next qualify the private wheel, then installed Room, then consider independent Kitchen coverage.
