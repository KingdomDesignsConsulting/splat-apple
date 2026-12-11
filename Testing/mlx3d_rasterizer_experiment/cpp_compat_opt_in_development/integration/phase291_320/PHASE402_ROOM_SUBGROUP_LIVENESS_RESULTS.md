# Phase 402 Room subgroup reduction elision

**Passed both frozen Room states.** The Kitchen shader preserved exact compact-loss training state and passed the paired cost gate on Room.

| State | Interaction rows | Dead subgroup visits | Baseline / candidate median step | Paired median B/A | Paired p90 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Directional | 64,085 | 32.46% | 20.426 / 19.662 ms | 0.953775 | 0.998827 |
| Ordinary | 36,307 | 57.29% | 17.086 / 16.315 ms | 0.937907 | 0.986934 |

The paired median savings were 4.62% and 6.21%. Directional p90 was close to parity. Native liveness exceeded 20% in both states outside the twelve alternating timing pairs. Independent audit authenticated 82 source bindings, Phase 398/383 Room anchors and Phase 401 shader provenance. Four raw 17-field buffers, four plans, two flag matrices, four checkpoint envelopes and 76 decoded fields passed verification. The native synthetic controls passed.

One worker admitted at 9%/10% 2.151 seconds apart. Minimum free memory was 53% and peak sampled active plus cache was 136,212,264 bytes. The lease closed. Room development scoring remains blocked at 14 of 15 poses.

| Private evidence | SHA-256 |
| --- | --- |
| CPU preflight | `75418775419200a249bac42800689b3de0892edc16fec1026f04a7506c2d8259` |
| Native supervisor | `db7053c86355b8d95e3790930cce8d8018a80eebb2926a58576f3c6a5fa6bfc5` |
| Native log | `0d1ec122b8cfc5a47515ba7684f5874c697d1c237859ce62482c3e86bc2c63a9` |
| Independent audit | `8a92eccbca9c2b80091a2f8e7b8cf342e03c4f85c65b4c0d440965731bfb2c4e` |

Advance to sustained training and cold recovery. Keep the current installed workflow as the baseline. [Contract](PHASE402_ROOM_SUBGROUP_LIVENESS_CONTRACT.md) · [Kitchen result](PHASE401_KITCHEN_SUBGROUP_LIVENESS_RESULTS.md)
