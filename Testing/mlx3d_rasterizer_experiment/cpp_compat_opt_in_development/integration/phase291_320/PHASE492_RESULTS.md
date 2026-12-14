# Phase 492 · Matched M4 timing and attribution

Kitchen consistently spent the most measured time in raster backward. Room consistently ranked loss and image gradients first, but the active-state worker spread was **1.10367** against the frozen **1.10** limit. Retain all measurements and withhold the Room performance conclusion. This was a baseline study with no speedup comparison.

## Matched M4 measurements

[Method](PHASE491_493_CONTRACT.md) · [Original 417–418 controls](PHASE417_418_FIXED_FILTER_PROFILE_CONTRACT.md) · [Auditor](../audit_phase492_profiles.py) · [Timing samples and receipts](PHASE492_TIMINGS.json)

Fresh serial order K R R K R K K R. Two warmups then 12 complete steps per state per worker, followed by two warmups and five separately fenced probes. 192 measured full steps and 80 measured diagnostic passes. Each reopens the fixed Phase 383 state. All values except spread are milliseconds. Median and p90 pool 48 measured updates per row. Spread divides the slowest worker median by the fastest. Last two columns are separately fenced medians from 20 samples each and cannot be added to infer full cost.

| State | Four worker medians | Median | p90 | Spread | Raster backward | Loss + image VJP |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| kitchen active | 51.303 / 51.239 / 51.291 / 51.185 | 51.250 | 53.232 | 1.00231 | 22.164 | 16.254 |
| kitchen ordinary | 51.369 / 51.581 / 51.703 / 51.761 | 51.575 | 52.180 | 1.00763 | 24.501 | 16.311 |
| room active | 16.951 / 17.409 / 16.213 / 15.774 | 16.637 | 25.626 | 1.10367 | 3.858 | 5.037 |
| room ordinary | 11.540 / 11.739 / 11.615 / 11.758 | 11.650 | 15.091 | 1.01887 | 2.807 | 5.021 |

The kernel paths are fixed forward, compact input pullback and subgroup tiles. Kitchen uses train-0049 and train-0000. Room uses train-0138 and train-0168 on the original matched states. The repaired 255-view v3 replay belongs to 491. Cross-scene elapsed times do not measure backend superiority.

## Verification

All eight reports passed the original loss, RGB, gradient, image cotangent, 19-field and checkpoint checks. Each worker recorded 42 tile calls, 56 filter-axis pairs and 84 allocator reads. All 16 GPU admission samples were 0%. Minimum free memory was 53%. Maximum sampled active plus cache was 656,121,328 bytes. All leases closed. No retries or omitted samples. Code and controls were unchanged. No development or final views were read.

The separate [Metal query](../Phase492CounterInventory.swift) exposed only GPUTimestamp at stage boundaries on this M4. It submitted no command buffers. No per-dispatch occupancy, traffic, atomics or stalls were measured. Synchronized software timings include observer overhead. The presence of Metal System Trace alone does not establish those counters.

## Exploratory timing check

For Room active, the first three measured steps had median costs 1.780×, 1.567×, 1.647× and 1.687× the last three in order. The other twelve blocks ranged from 0.983× to 1.015×. Sample six exceeded the mean of its two neighbors in all sixteen blocks. The [host check](../run_phase407_subgroup_profile.py#L130-L136) runs outside the clock before that sample. These observations suggest a controlled warmup experiment. They do not establish causation or change the decision.

## Reproduce

Use the 417–418 commands with fresh names and keep their original internal phase identifiers. Verify each scene’s CPU digest and source list before each guarded worker. In chronological order supply all eight JSONs to audit_phase492_profiles.py with --kitchen-cpu, --room-cpu, --reports and a new --out. The audit returned integrity PASS and timing INCONCLUSIVE. SHA-256 values follow.

- Audit `77bdf7563670a5f52d00b9bdd3e0dfbb6705ecba6c6e9be444b100d50aae6b73`
- Kitchen preflight `f49003c24561ff9a8251ba2eddf33344db2b8f56f02e28dd497b606366cbcc12`
- Room preflight `69e77b5a75b14b8e4b8140e41bc8013b46ad393d92be7fbbd908e872a5637641`
- Sequence log `254b4a61edd3e8999b951b71f93c691a32da88503a0980c9d6074148d90b77a8`
- Metal inventory `a9b11d408d41d32ff88eb1ab88fc9489437c083de29a4edadc3f50564b0a74a7`

## Decisions

- 492 · EXACT PASS · TIMING INCONCLUSIVE. Kitchen consistently led in raster backward. Room active spread 1.10367 exceeded 1.10. Preserve every run and resolve measurement before optimizing.
