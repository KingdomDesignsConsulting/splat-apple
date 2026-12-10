# Directional worklist and pullback costs on retained M4 captures

Both captures qualified before timing in one guarded worker. The production host worklist and experimental device worklist agreed exactly on the selected interaction positions, order and per-row offsets. The checked replay budgets were 310 original tile visits in Kitchen and 37,032 in Room. Production and experimental replay yielded the same directional gradient bytes, and the isolated ordinary projection pullback matched the retained position gradient. The CPU audit verified both complete gradient hashes against the earlier integrated native archive.

| Synchronized mechanism | Kitchen median | Room median |
| --- | ---: | ---: |
| Complete host plan, including list materialization and upload | 0.780 ms | 0.114 ms |
| Complete experimental device plan, including count and visit fences | 1.134 ms | 0.629 ms |
| Host array exposure only | 0.002 ms | 0.001 ms |
| Host stable worklist only | 0.751 ms | 0.101 ms |
| Host plan array realization only | 0.004 ms | 0.004 ms |
| Eligibility and any-selected fence | 0.192 ms | 0.174 ms |
| Ordinary world projection VJP, fenced | 2.693 ms | 1.701 ms |
| Directional factors and finite fence | 0.295 ms | 0.252 ms |
| Tile replay, separately fenced | 0.463 ms | 0.235 ms |
| Ordered reduction and finite fence | 0.243 ms | 0.231 ms |

The median of seven paired device-to-host ratios was 1.419× in Kitchen and 5.497× in Room, with the device plan slower in all fourteen observed pairs. The experimental device plan is rejected on this measured cost evidence. The standalone ordinary world projection VJP was the largest timed mechanism in both captures. The separated measurements introduce completion fences and use already bound inputs, so each result is specific to its boundary. End-to-end overlap and timing decisions require their own evidence.

The independent readback verified 40 source files, the complete worker and log stamps, all stage samples and both gradient hashes. Both admission samples were 0% under the shared 15% ceiling. The experiment used captured arrays and opened no dataset images or target pixels.

[Mechanism contract](PHASE377_DIRECTIONAL_MECHANISM_CONTRACT.md) · [Native readback](phase377_directional_mechanism_readback.json) · [Earlier integrated gradient proof](PHASE375_INTEGRATED_DIRECTIONAL_VJP_RESULTS.md)
