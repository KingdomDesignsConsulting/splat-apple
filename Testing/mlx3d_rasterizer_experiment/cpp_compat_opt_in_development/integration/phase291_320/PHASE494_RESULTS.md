# Phase 494 · Room warmup stability

A used two active warmups and B used sixteen. B’s active triplet ratios stayed within 1.012–1.044. Its second active median was 19.871 ms while its other three medians ranged from 14.912 to 15.022 ms. The sixteen-warmup schedule does not qualify for timing claims. Ordinary-state measurements also showed a high worker in A. No outlier was discarded.

All eight fresh workers passed the numerical, checkpoint, dispatch and guard gates. Loss plus image VJP led all B states. Every row below pools 48 synchronized measured steps. Worker columns follow within-arm chronological order. The warmup totals cover full updates only. No code or package was promoted.

| Arm and state | Worker medians, ms | Pooled median / p90, ms | Spread | Early/late ratios | Sample six, ms | Warmup totals, ms |
| --- | --- | --- | ---: | --- | --- | --- |
| A active | 16.688 / 18.368 / 17.828 / 18.218 | 18.114 / 25.754 | 1.1006 | 1.640 / 1.607 / 1.531 / 1.415 | 27.988 / 25.763 / 24.571 / 27.051 | 85.322 / 70.077 / 68.607 / 65.383 |
| A ordinary | 11.759 / 11.610 / 16.453 / 11.674 | 11.766 / 17.768 | 1.4171 | 1.022 / 1.000 / 1.137 / 1.015 | 17.081 / 22.078 / 17.310 / 16.334 | 34.673 / 35.549 / 39.816 / 38.911 |
| B active | 14.939 / 19.871 / 15.022 / 14.912 | 15.048 / 23.875 | 1.3326 | 1.014 / 1.044 / 1.017 / 1.012 | 23.022 / 29.418 / 28.180 / 27.929 | 341.922 / 350.075 / 322.868 / 337.262 |
| B ordinary | 11.878 / 11.756 / 11.598 / 11.699 | 11.759 / 13.931 | 1.0241 | 1.085 / 1.011 / 1.042 / 1.020 | 15.408 / 22.267 / 22.430 / 21.925 | 35.351 / 40.190 / 34.180 / 36.551 |

Minimum free memory 56%. Maximum observed active plus cache 143061174 bytes. Highest admission reading 0%. All eight leases closed.

Independent audit SHA-256 `fee16b5833b50657a5063627c758cc35af7ae0c57ec4d42389f8d1f4c1f01b4e`. [Full-step samples, warmups and evidence hashes](PHASE494_TIMINGS.json).

## Reproduction

Use the [frozen design](PHASE494_CONTRACT.md) and the [417 environment](PHASE417_418_FIXED_FILTER_PROFILE_CONTRACT.md). Run test_phase494_observer.py, then run_phase494_warmup.py --arm A or B with --cpu-preflight --out NEW.json. After review bind PHASE494_PREFLIGHT and PHASE494_PREFLIGHT_SHA to the matching receipt. Run --attest-m4 with fresh outputs in AB BA BA AB order. Release each lease and yield five seconds for Triangle Splatting. Verify with audit_phase494_profiles.py --a-cpu A.json --b-cpu B.json --reports followed by the eight paths in time order and --out NEW.json. Sequence log SHA-256 `1bf83ae7ee1d63d7ed14b71ae067e90687138a4dfacf8f4dcbb3eff5e73fe5a1`.

## Decisions

- 494 · EXACT PASS · TIMING INCONCLUSIVE. Sixteen active warmups removed the early-to-late imbalance in all four trials. Worker spread 1.33257 failed 1.10. Retain all runs and investigate host checks.
