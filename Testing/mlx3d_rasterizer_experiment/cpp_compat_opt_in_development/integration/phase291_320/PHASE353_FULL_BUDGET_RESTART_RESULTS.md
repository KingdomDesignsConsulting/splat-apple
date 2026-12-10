# Full-budget corrected training recovery on Apple M4

At 640 × 480, the opt-in corrected trainer reached step 600 on the frozen 255-view Kitchen training store. The uninterrupted run and the branch resumed from the authenticated Phase 345 step-121 checkpoint produced the exact same final checkpoint bytes, all 19 tensors, lineage, sampler, RNG, loss and float32 preview binding. A separate preview command produced a valid decoded RGB PNG and recorded 647,730 tile interactions. A request for step 601 from the authentic final checkpoint exited with the step-limit diagnostic and left no output.

The independent audit reopened the two prior Phase 345 training receipts and all six new process receipts. The 600 recorded view indices matched the global schedule across the two wraps. The resumed and uninterrupted branches matched every population transaction, including child ID allocation. All five edits retained 4,096 Gaussians.

| Step | Clones | Splits | Prunes | Next stable ID |
| --- | ---: | ---: | ---: | ---: |
| 120 | 53 | 75 | 128 | 4,299 |
| 240 | 53 | 75 | 128 | 4,502 |
| 360 | 46 | 82 | 128 | 4,712 |
| 480 | 59 | 69 | 128 | 4,909 |
| 600 | 46 | 82 | 128 | 5,119 |

| Process | Training loop | End-to-end wall |
| --- | ---: | ---: |
| 0 → 600 | 52.696 s | 53.438 s |
| 121 → 239 | 10.191 s | 10.444 s |
| 239 → 255 | 1.380 s | 1.644 s |
| 255 → 510 | 21.216 s | 21.467 s |
| 510 → 600 | 7.312 s | 7.535 s |
| Step-600 standalone preview |  | 0.270 s |

The uninterrupted training loop averaged 11.39 updates per second. Peak process RSS was 228,327,424 bytes, measured on the 255 → 510 segment. The same sampler slot at steps 255 and 510 recorded losses of 0.1978638470 and 0.1787807941, respectively. Final loss was 0.1971950233 for both branches. These are training diagnostics for the frozen seed and recipe.

The first attempt closed its lease without worker admission after detecting a competing process. The fresh retry completed six serialized native processes and recorded 0% at all twelve admission samples under the shared 15% ceiling. The archived verifier matched every source file in the run manifest against Git tree `ec8f12b3e557e39b8b85040b7810f3016e2f4d48`. Inputs were prepared training frames only, with no development or final image access.

The endpoint checkpoint SHA-256 is `569e2a43216bd8971ad47ee858620b23cd74aa1bc12dd5c4182b2300dfb560ca`. Use the matching step-600 preview descriptor and its receipt digest for preview or export. The standalone preview PNG SHA-256 is `e3c758c7d462140ed2834b8b6e807915447561c8264f783a39a80eb6d4898f72`.

[Experiment contract](PHASE353_FULL_BUDGET_RESTART_CONTRACT.md) · [Independent CPU readback](phase353_full_budget_readback.json)
