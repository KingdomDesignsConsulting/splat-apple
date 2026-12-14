# Phases 423–425 · Exact fixed-filter input gradient

The [synthetic gate](PHASE423_FILTER_ADJOINT_CONTRACT.md) at 96fa847dfe751d72582b062120a01159bbcb0c2a reused the fixed forward filter. The adjoint takes the three active lanes through vertical then horizontal filtering. Reversing tap lookup and accumulating in descending source order matched all 40 comparisons across eight inputs, including the complete image gradient. Ascending offsets missed 32 despite matching scalar losses. Independent audit 37cd241681535fb5e08e3492ce9cb465b6e58cc410952a3d4e93c0df41ca0373.

The [paired test](PHASE424_425_ADJOINT_COST_CONTRACT.md) at dc092e565a39e2236e48f8c35abe5fa01fc8a1f8 retained Phase 401 subgroup tiles in both arms and changed only the pullback from the Phase 409 control. Each worker observed 60 tile calls, 64 forward pairs and 32 candidate adjoint pairs. All signed outputs, detached and actual cotangents, optimizer, 19 state fields and complete checkpoints matched. Medians cover 12 synchronized alternating pairs per state after two warmups.

| Scene and state | Control ms | Candidate ms | Median paired ratio | Cost gate |\n| --- | ---: | ---: | ---: | --- |\n| room active | 15.890 | 12.774 | 0.849000 | True |
| room ordinary | 13.433 | 10.089 | 0.766451 | True |
| kitchen active | 53.003 | 43.937 | 0.845463 | True |
| kitchen ordinary | 52.514 | 43.929 | 0.841366 | True |

Paired p90 ratios in table order were 1.410705, 0.828494, 0.871389 and 0.868022. Room active has substantial tail variation. The preregistered decision uses the median in every case. These fixed-state measurements do not establish sustained speed, installed behavior or earlier quality crossing. Never add the gains to Phase 412. Independent audit SHA-256 values 19cd5f8437967e495849bb5cde608e0bb5212e464dd471fc31702bd8d3a5c971 and 227d77e9e8456949bdbea803517f0aca3513d7dfc821869e21d866c2b2506eb0.

| Private record | Receipt SHA-256 | Log SHA-256 | Script SHA-256 |
| --- | --- | --- | --- |
| phase423-adjoint-cpu-20261214-092219.json | 06aa7b4a2dff3a2f3fb000d4771515a8fdc787e85571e2139f258b05ee79fc66 | 254d9aa8005577253ac593071a5eff8f85bc1f6039ffb30e8116e7bb3d0bfca8 | d786f39851aa6ef5362d1553691f3084edd855ec7a383a244a9f9e5a0e744eb3 |
| phase424-room-cpu-20261214-092420.json | 82018c6a5a5a9dfbb284088fff588aa19a4ce65efaab196b40f018341da32e58 | 7a10e6a21204d1dbd0904a9af60f52391e48caad024ede4e4370723e442bcf42 | 5a15b141f36e0e0b98e447768b26e730bdcdc384139ca4483feb33f1020df503 |
| phase425-kitchen-cpu-20261214-092420.json | 92bccc9f4e26cf03396d665f3f30fb75ae7f012b4d0b94d35d9dd4dc68dfda94 | 3e68aaa2d4e6adb6e77b2cfb17ccf9df5aa6edbb226f33c1a6ba5b7e8aa1a2cc | 914715271ce8fe9f9c3954c17b2e13b9459300a9a455acacfa2e3b822ea6facb |

### phase423-adjoint-20261214-092328.json

94 source entries, 1 fresh worker(s), 0 reused. GPU readings in order by worker (%) 9/10. Free memory at admission (%) 60. Minimum observed free 58%. Sampled active plus cache maximum 452545416 bytes. Lease closed.

| Private record | SHA-256 |
| --- | --- |
| Supervisor | ca01a949cfcef1aa4b50d3db4af932b1ff55c8cf9d7728c0e9f7d048ed2178be |
| Commands | d4a63bda0e9a720bf6ffccb55a084c38c82e53693b5fb43ffc49f769a55e9725 |
| Log | 19e2675b301df6514c740ab61bcdb96f3fc9e977ad1b5dd29da129039d1acab2 |
| Manifest | 589c0e673ae316a63815ebc4537aff05a1a5402130a59fdca708750b7fb0d037 |
| Runtime | c4ed4b3acba61a083a5a23fbd9388f1ccbdd44579c7b951506393115f4e730fa |

### phase424-room-20261214-092523.json

96 source entries, 1 fresh worker(s), 0 reused. GPU readings in order by worker (%) 10/0. Free memory at admission (%) 60. Minimum observed free 60%. Sampled active plus cache maximum 136720582 bytes. Lease closed.

| Private record | SHA-256 |
| --- | --- |
| Supervisor | bd9c2e89c14663dd746fda1cbb2a48a1045e8c4d098e65db8be360caaca3157e |
| Commands | c4e85506f71d2255a1992152eee4eea66f8d3dabc82c9f3dc42c9b82275fd466 |
| Log | 8c28b362be8ad99b0f056852f0258bb3edfa0de16c594e84cabdc020d592b6f9 |
| Manifest | 832a642d53297365f55e6851b54247e1de9b10620fa419fcde8fce9b426a795b |
| Runtime | c4ed4b3acba61a083a5a23fbd9388f1ccbdd44579c7b951506393115f4e730fa |

### phase425-kitchen-20261214-092523.json

96 source entries, 1 fresh worker(s), 0 reused. GPU readings in order by worker (%) 0/6. Free memory at admission (%) 61. Minimum observed free 58%. Sampled active plus cache maximum 603413308 bytes. Lease closed.

| Private record | SHA-256 |
| --- | --- |
| Supervisor | 3d8d3cf77eea4dfa3f56f3618e157a7be8373162e6b9fdbe9bdfb3831fbdf6e8 |
| Commands | 312f7b053721aa91188c90aa7cb05a7ea42a81f75654085f721b25d44daa294d |
| Log | 2691714a21c401037b7e5774cd51c7f53d08d661d68855ac124c1bfaee7044fc |
| Manifest | 6f3478700286882e00b15ffb3d762dbaeca71e3af226e5dee0cd7615562ac008 |
| Runtime | c4ed4b3acba61a083a5a23fbd9388f1ccbdd44579c7b951506393115f4e730fa |

## Decisions

- 423 · PASS. Select descending source offsets globally. Reject ascending.
- 424 · PASS WITH TAIL CAVEAT. Room passed both median cost gates. Retain the noisy active p90.
- 425 · PASS. Advance to a separate sustained and memory comparison against Phase 409. Keep Phase 414 wheel unchanged.
