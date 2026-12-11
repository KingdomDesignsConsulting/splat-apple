# Phase 393 first native attempt

The first seed-20403 campaign completed and verified the v4 worker. The first compact-loss worker completed its raw updates and checkpoint capture, then the supervisor reported failure at archive readback. The Phase 393 compatibility wrapper called the patched Phase 392 entry recursively. This is a harness failure. No time-to-quality verdict follows from this attempt and its workers will not be reused.

The minimal correction binds the original archive reader before applying the scoped patch. A guarded synthetic readback reproduced the recursion and then validated all 11 observations with the fixed wrapper, including rejection of a tampered checkpoint. The actual six-job CPU preflight passed again. After the first supervisor released its lease, the corrected source was frozen for a fresh AB/BA/AB campaign under the same protocol.

| Private evidence | SHA-256 |
| --- | --- |
| First attempt supervisor | `d443535fac5e7223fbaeec66cb2348d9319243d43d891b7d6a3b36e2490459dd` |
| First attempt log | `73dc5cfd1a7609d3f951782a4f495e8022276384a6902ece6f1c84cee4becc61` |
| Corrected source | `1c24e7adc04026907ba7540a5d2c48c6bfaeaa2128767018691269b61c58c453` |
| Corrected CPU preflight | `ffb1c02bb11eb316f8485dc972094227a558620cba06e7e947b69f5cedb66ea7` |

[Unchanged qualification contract](PHASE393_KITCHEN_SECOND_SEED_CONTRACT.md)
