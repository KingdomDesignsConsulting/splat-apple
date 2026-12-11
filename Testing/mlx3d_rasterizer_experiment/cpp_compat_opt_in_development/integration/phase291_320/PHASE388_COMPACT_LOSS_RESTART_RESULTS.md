# Phase 388 · Sustained exact Room restart with compact loss VJP

**Passed.** The frozen three-lane loss candidate completed a full 241-step Room trajectory and an independent cold continuation from step 117 through 241. Both candidate endpoints matched the retained genuine v4 control byte for byte, including the header, all 19 decoded tensors, the corrected preview descriptor and the float32 preview digest. The native workers used source `03741ec1dcd2c54ccf0cf3769c347edcfac1c208`. The independent auditor matched all 73 manifest files to their GitHub blobs. [Frozen contract and reproduction](PHASE388_COMPACT_LOSS_RESTART_CONTRACT.md)

| Worker | Steps | Directional activations | Admitted GPU utilization |
| --- | --- | ---: | --- |
| Uninterrupted candidate | 0 → 241 | 52 | 7%, 6% |
| Candidate checkpoint prefix | 0 → 117 | 19 | 0%, 7% |
| Cold resumed candidate | 117 → 241 | 33 | 6%, 6% |

The 124-step cold suffix crossed the population edits at steps 120 and 240. It reproduced the original 83/45/128 and 87/41/128 clone/split/prune counts and the full 241-exposure sampler and worklist trace. It exercised the eight-row directional update at step 121 and the three-row update at step 238. Independent CPU readback matched the nine candidate loss, RGB and five-gradient signature sets at steps 118–121 and 237–241. It matched the four available v4 signature sets at steps 238–241.

| Private evidence | SHA-256 |
| --- | --- |
| Step-117 cold input | `14bfef116c41f19ca60d17c7cf2451d853e55655459961c9b8e5b9ddf6ea05f9` |
| Shared step-241 checkpoint | `f229bbb909e871aeb52d88e26f44eb57693bac8f87a21772f41330a425f15518` |
| Corrected float RGB | `ea1cd465e944953390186272e0908f98a631dc7397d23602920ceb0d34b5f108` |
| Initial GPU admission-only attempt | `38df19ac110aaf0fc35b725bf9c13ee129d13cd73e49599e3ad196285ded7fd0` |
| Complete retry supervisor | `291409c8341010712105157e55657f968420d0482534810489be211d8a54662c` |
| Uninterrupted worker | `d3f778743b8b0522bce24c2937fcf6ff2f158b0a15caa10ab1104bb67b7898ac` |
| Prefix worker | `a816755b38479e78ba5047d9abeff4aabf76a6b64ea1f6407c7f479acf5e1ef3` |
| Cold resumed worker | `c709e363c2de3638e39e850d8bd6dfe578f05aa839fa910ed8a76024b531e028` |

The first attempt closed after 12 GPU readings without two consecutive samples at or below 15%. It launched zero workers. The bounded retry admitted three fresh workers with samples at least 2.14 seconds apart and 65% free memory at admission. Minimum sampled free memory was 61%. Each child held the 6 GiB cache cap through its corrected preview, and the largest observed live-plus-cache allocation was 2,251,708,109 bytes. The retry lease lasted 58.869 seconds. Private checkpoints and raw training artifacts stayed on the host.

**Decision.** The candidate qualifies for a controlled experimental integration gate. Phase 387 measured 6.68–8.21% median paired complete-step savings on four frozen states. This phase adds exact sustained and cold Room evidence. Its instrumented, unpaired elapsed times are execution evidence. The next test is a longer paired comparison on Kitchen and Room with the same exactness and resource requirements, followed by a candidate-specific installed-package workflow. [Phase 387 paired timing and exactness](PHASE387_THREE_LANE_LOSS_RESULTS.md)
