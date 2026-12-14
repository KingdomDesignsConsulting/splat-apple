# Phase 495 · Host check placement

All eight fresh workers passed exact checks and closed. With 16 active warmups fixed, A checked before sample six and B before five. Both checked before sample twelve. The paired statistic exceeded one in every pair, with medians above 1.10 in both states.

| State | Four paired ratios | Median |
|---|---|---:|
| Active | 3.07037, 1.71501, 2.60876, 2.26571 | 2.437235 |
| Ordinary | 2.94282, 1.55028, 2.40135, 2.59364 | 2.497494 |

B cleared active spread but missed ordinary spread at 1.185. Loss and image VJP ranked largest in all 16 observations. One ordinary B fenced p90/median reached 1.463 against a 1.30 limit. Retain sample twelve and the tails in the timing record. This association establishes neither a hardware cause nor a speedup.

| Arm and state | Worker medians, ms | Pooled median / p90, ms | Spread | Early/late ratios | Sample six, ms | Warmup totals, ms |
| --- | --- | --- | ---: | --- | --- | --- |
| A active | 17.068 / 20.571 / 15.573 / 17.545 | 19.206 / 23.714 | 1.3209 | 1.480 / 1.006 / 1.025 / 1.455 | 24.438 / 21.916 / 23.408 / 20.351 | 372.263 / 852.625 / 325.586 / 343.119 |
| A ordinary | 11.780 / 16.329 / 11.734 / 11.963 | 12.208 / 17.752 | 1.3916 | 1.009 / 1.029 / 1.018 / 1.018 | 22.072 / 16.318 / 17.978 / 16.119 | 36.208 / 36.181 / 34.094 / 33.756 |
| B active | 15.486 / 15.401 / 15.289 / 15.451 | 15.339 / 27.430 | 1.0129 | 1.061 / 1.074 / 1.016 / 1.046 | 15.697 / 16.649 / 16.401 / 15.957 | 345.466 / 372.171 / 318.270 / 342.027 |
| B ordinary | 11.569 / 13.709 / 11.850 / 11.856 | 11.927 / 18.416 | 1.1850 | 1.025 / 1.103 / 1.022 / 1.092 | 13.680 / 14.008 / 14.058 / 12.056 | 36.708 / 33.992 / 38.663 / 33.908 |

Minimum free memory 56%. Maximum observed active plus cache 143061174 bytes. Highest admission reading 0%. All eight leases closed.

Independent audit SHA-256 `275cd24f8ce4199941acbb833b64354fe599ba5a7c6bc106921d3bda94bdb2af`. [Full-step samples, warmups and evidence hashes](PHASE495_TIMINGS.json).

## Reproduction

Use the [frozen design](PHASE495_CONTRACT.md) and the [417 environment](PHASE417_418_FIXED_FILTER_PROFILE_CONTRACT.md). Run test_phase495_observer.py, then run_phase495_placement.py --arm A or B with --cpu-preflight --out NEW.json. After review bind PHASE495_PREFLIGHT and PHASE495_PREFLIGHT_SHA to the matching receipt. Run --attest-m4 with fresh outputs in AB BA BA AB order. Release each lease and yield five seconds for Triangle Splatting. Verify with audit_phase495_profiles.py --a-cpu A.json --b-cpu B.json --reports followed by the eight paths in time order and --out NEW.json. Sequence log SHA-256 d9fe0756fa47dbe775b0a99cd416f2f10b7a17cb74a7de37ca33b4e2bd6b2787.

## Decisions

- 495 · ASSOCIATED · TIMING INCONCLUSIVE. Keep the numerical controls and defer kernel selection. The timing spike tracks check placement in both states, but neither schedule qualifies.
