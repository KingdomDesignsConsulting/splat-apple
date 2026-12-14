# Phase 499 · Dense Room renderer tails

Use [499](PHASE499_CONTRACT.md) with the [498](PHASE498_RESULTS.md) cold step-255 checkpoint and train-0251. No target reads. Two CPU implementations agreed.

| Resolution | Nominal | Padded | Action |
|---|---:|---:|---|
| 384 × 256 | 186,360 | 191,131 | Original float anchor |
| 1024 × 576 | 677,041 | 685,660 | Largest eligible center crop |
| 2560 × 1440 | 3,240,074 | 3,261,079 | Public descriptor rejected on CPU. No dispatch |

An initial admission window closed without launching a worker (SHA-256 85162f705205e6abcf5a2ef1b70df95c29ae728b27723de95161a844c75ffbaa). After two quiet samples outside the lease, the new sequence used the original admission checks. Each worker released its lease and yielded at least five seconds for Triangle Splatting.

## Synchronized public renderer (ms)

| Arm in order | Median | p95 | p99 | Worst |
|---|---:|---:|---:|---:|
| original | 4.3987 | 7.8021 | 9.2229 | 9.3821 |
| wide | 9.8953 | 15.0577 | 17.4842 | 18.2297 |
| wide | 9.8572 | 11.9126 | 15.6212 | 17.9654 |
| original | 4.3309 | 7.6392 | 8.9873 | 10.5689 |

All 1,024 measured calls plus 16 warmups passed frame identity and interaction checks. Original median and p99 ratios were 1.0157 and 1.0262. Wide ratios were 1.0039 and 1.1193. Limit 1.10 each. Timing INCONCLUSIVE. One camera on M4. No QHD latency estimate or throughput comparison.

[Full samples and hashes](PHASE499_TIMINGS.json) include four warmups first in each seconds array. Independent audit SHA-256 79a36379bb4c57051980ae63735735c876bc28fdb52a85c067dc741faa790222.

## Reproduction

Bind ROOM499_REPORT and ROOM499_SHA to 498. Run run_phase499_tails.py --arm original or wide --cpu-preflight --out NEW.json. After review set PHASE499_PREFLIGHT and PHASE499_PREFLIGHT_SHA for that arm. Use separate --attest-m4 launches and fresh paths in table order. Verify with audit_phase499_tails.py --reports A B C D --pins SHA1 SHA2 SHA3 SHA4 --preflights ORIGINAL WIDE --cpu-pins SHA_O SHA_W --out NEW.json.

## Decisions

- 499 · EXACT · TIMING INCONCLUSIVE. Retain the 1,024-side limit. QHD exceeds both dimension and projected interaction limits.
