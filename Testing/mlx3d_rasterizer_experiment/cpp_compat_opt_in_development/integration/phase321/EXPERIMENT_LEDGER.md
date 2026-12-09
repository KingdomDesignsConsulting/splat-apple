# Successor recovery campaign

The Phase 320 engineering report at 2c63608643ed9f75f60a7521a5cf8bf2b1936b2b retains the Phase 260 SH0 trainer and the Phase 295 filename-order control. The Phase 299 Metal pilot verified the direct shape derivative for the two original failing rows. Phase 318 found a separate five-step violation on the selected baseline.

| Assignment | Owner | Scope |
|---|---|---|
| P321 implementation | Kernel specialist | Opt-in full-population direct shape derivative with fixed-order reductions and bounded workspace |
| P321 recovery | Qualification specialist | Run original Phase 287, Phase 296 and Phase 318 recovery fixtures under the unchanged M4 supervisor |
| P321 verification | Independent reviewer | Compare gradients with a separate reference and audit numerical, resource and integration coverage |
| Integration | Lead architect | Coordinate the serial GPU queue, record dispositions and publish each experiment to GitHub |

Recovery is the first gate. Retain the original camera schedule, checkpoint identities and acceptance tolerances. Report resource use and complete-step timings after numerical qualification. The Phase 317 held-out set is already scored against the selected baseline. Future reconstruction comparisons require a separately frozen evaluation cohort.
