# Phase 422 · Kitchen order sensitivity

The [CPU diagnostic](PHASE422_PAIRED_COST_DIAGNOSTIC_CONTRACT.md) used existing receipts only. No new GPU timing or Room expansion. The ratio is candidate divided by control. Each order has six measured pairs. The last column is the range of all 12 medians formed by dropping one measured pair at a time.

| Phase and case | Control first | Candidate first | ≤0.98 | Omit one |
| --- | ---: | ---: | ---: | ---: |
| 401 active | 0.891720 | 0.897670 | 12/12 | 0.893362–0.893705 |
| 401 ordinary | 0.878630 | 0.870963 | 12/12 | 0.874503–0.876358 |
| 421 active | 0.945547 | 0.979178 | 8/12 | 0.965249–0.971309 |
| 421 ordinary | 0.989448 | 1.014412 | 4/12 | 0.993643–0.993754 |

Phase 401 changed subgroup liveness under compact loss. Phase 421 changed the scratch layout and barrier under the fixed forward filter. Compare within each experiment only. Neither order nor the removal of a single pair changes the ordinary-state rejection. No primary evidence was discarded. Independent audit SHA-256 0512a34622e74ffda5c60b57198be8c7de64004c8086dfe62a92a12e83d6df27.

| Private record | Receipt SHA-256 | Log SHA-256 | Script SHA-256 |
| --- | --- | --- | --- |
| phase422-paired-cost-20261214-092502.json | 783f2eef08c261f873afd562322a0b04b3960fdd0321337de77459759dbbb42a | 8f9ec442477a9b264774bc35e87abf41da66daf05f355e30fdf1d638395af3bf | fcc00f4910600ecb01a526fee51bdd13a488c126572478ddf2f1d2a185d58b02 |


## Decisions

- 422 · ROOM BLOCKED · CPU ANALYSIS PASS. Close the two-bank experiment. Both run orders missed the ordinary-state threshold.
