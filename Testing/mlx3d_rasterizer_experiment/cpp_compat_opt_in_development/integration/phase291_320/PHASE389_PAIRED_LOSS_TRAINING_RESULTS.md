# Phase 389 · Sustained paired compact-loss training

**Both scenes passed exactness, timing variation and cost.** Eight fresh v4 or compact-loss CLI workers completed 3,364 total training updates on the pinned M4 stack. Every endpoint matched the genuine retained v4 checkpoint and corresponding preview descriptor bytes, including all 19 decoded tensors and the header. Camera exposures, directional worklists, population edits, and float32 preview frame digests matched the frozen controls. [Frozen contract](PHASE389_PAIRED_LOSS_TRAINING_CONTRACT.md)

| Scene | Steps per arm | Order | v4 training s | Candidate training s | Candidate/v4 |
| --- | ---: | --- | ---: | ---: | ---: |
| Kitchen | 600 | v4 → candidate | 57.119 | 54.215 | 0.949166 |
| Kitchen | 600 | Candidate → v4 | 51.282 | 48.697 | 0.949583 |
| Room | 241 | v4 → candidate | 5.908 | 5.196 | 0.879560 |
| Room | 241 | Candidate → v4 | 5.613 | 5.419 | 0.965533 |

Kitchen's median paired ratio was **0.949374** (5.06% faster). Room's was **0.922547** (7.75% faster). The two Room pair ratios ranged from 0.879560 to 0.965533, with a spread of 1.097745 just inside the 1.10 limit. Kitchen's spread was 1.000439. The two-pair medians describe a bounded screen, with more variability on Room. Training elapsed includes initialization, prepared-target streaming, updates, edits and matched observation. Offline setup, descriptor ingest, process startup and corrected-preview publication are outside the comparator. Including observed one-time filter setup gives median ratios 0.949449 and 0.923303.

The original admission window launched zero workers after twelve readings with no qualifying pair. The retry finished all eight, with six busy readings, highest admitted utilization 15%, minimum admitted free memory 56% and minimum observed free memory 50%. The retry lease lasted 395.121 seconds. Maximum sampled MLX live plus cache was 6,451,596,753 bytes. The independent readback reopened all final artifacts and recalculated the paired statistics from worker receipts. The executed source freeze is `3c65084aeffc7cc0b2ffd2057b462118f807524e`.

| Private evidence | SHA-256 |
| --- | --- |
| Initial no-launch admission report | `215c978fa8ceda88bda54bf5c7c3134adee98deb33cbb6a89e6fd501063330d9` |
| Complete retry supervisor | `9d1d349f41c14c1ca142232c4f3e07c7cdf235c3a898732bc9b0bf4ee9661e85` |
| `kitchen-p1-v4` worker | `2bcd2220afe4da68e59f501bf5cae1e3b24ffec38862e87c48a04ce25d8f06df` |
| `kitchen-p1-loss-three` worker | `016ced873cfee4bd219346e5abe57fd757f815f0d75217608aa12df442c50fc8` |
| `room-p1-v4` worker | `f4e3c777f1ee4d97672466b13bf58fec373629b697df5acbd4d3551dadcd25c2` |
| `room-p1-loss-three` worker | `e9b3a0c21869e0a02ce9ff23e895b5776b2f3c01bd8bd1a00cdc5f7c174e459e` |
| `kitchen-p2-loss-three` worker | `b0809b2244ff1208a55cb0fa3c9d52951ded8d17f3881ea8bb968073449ba297` |
| `kitchen-p2-v4` worker | `0ec49a9d13f5a3e0e6028e1a5718b9472e3cb1f07f718215e8686c26c918fc30` |
| `room-p2-loss-three` worker | `9033514a38fc507a6eb17251c53e0bfdfe6ab1192152c0ca95c0b09c4b37449c` |
| `room-p2-v4` worker | `13e87eb1c087ce01e5747a25e9647f16370fa29dc0142621eb10e5b7e5448b0b` |

**Decision.** Advance to the isolated installed compact-loss workflow. Keep training inputs, raw outputs, and the wheel private. [Installed workflow contract](PHASE390_INSTALLED_COMPACT_LOSS_CONTRACT.md)
