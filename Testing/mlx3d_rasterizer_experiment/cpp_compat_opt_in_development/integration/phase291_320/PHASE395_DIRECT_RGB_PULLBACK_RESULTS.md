# Phase 395 · Direct RGB pullback result

**Native equality passed on all four states. The complete-step cost gate failed on all four.** Retain the existing Phase 387 compact-loss route as the control. The direct pullback removed a five-lane cotangent repack without improving the complete step by the preregistered 2% median in every state.

| Scene | State | Compact median | Direct median | Paired median direct/compact | Paired p90 |
| --- | --- | ---: | ---: | ---: | ---: |
| Kitchen | Active | 73.768 ms | 73.806 ms | 1.000533 | 1.013052 |
| Kitchen | Ordinary | 78.664 ms | 77.540 ms | 0.988909 | 1.002016 |
| Room | Active | 21.442 ms | 21.468 ms | 0.994291 | 1.016288 |
| Room | Ordinary | 17.532 ms | 17.100 ms | 0.983568 | 1.035620 |

Each case used two warm and twelve measured alternating pairs from authenticated identical starts. The paired ratio is the median of ratios within pairs, which can differ from the quotient of the two route medians. Filter provisioning was outside the stopwatch. The numerical verification included actual loss, RGB, image cotangent, all five parameter gradients, all 19 decoded state fields and full checkpoint bytes. No raw, development or final pixels were opened.

## CPU mechanism and native resource evidence

The synthetic witness on MLX 0.32.4 CPU passed all 13 scalar-loss and image-gradient byte comparisons, including zero and negative inputs, and rejected three malformed shapes. The recorded lazy graph replaces the backward five-lane concatenation and its two zero lanes with three directly associated RGB contributions. The graph showed four convolution nodes in both cases. The removed stack represents 18,432,000 logical bytes for Kitchen and 5,898,240 for Room. These are tensor sizes rather than measured allocation or memory traffic.

An independent replay of stored evidence verified 77 source identities, worker logs and receipts, the original compact control, all four paired checkpoint proofs and the measured timing distributions. Kitchen was admitted at 13% and 12% GPU load, then Room at 13% and 13%. Peak sampled MLX active plus cache was 603,413,564 bytes. The supervisor released the lease after both workers recorded.

| Artifact kept on the native host | SHA-256 |
| --- | --- |
| Native supervisor | `37f1358da5729f156ba2056ab9abafde85311f10edd975e2be64c80583efde78` |
| Independent signature and timing readback | `f9d8f84c958266b444324faba8ae45a632c5cdb821c591787ff15dd99eb70eb4` |

Use refreshed compact-loss stage attribution to choose whether to investigate further loss fusion or raster backward. Preserve the protected control and this cost disposition.

[Contract](PHASE395_DIRECT_RGB_PULLBACK_CONTRACT.md) · [Compact control](PHASE387_THREE_LANE_LOSS_RESULTS.md)
