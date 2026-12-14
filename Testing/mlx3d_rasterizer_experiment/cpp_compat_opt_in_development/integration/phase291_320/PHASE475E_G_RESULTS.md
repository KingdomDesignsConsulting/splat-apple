# Room 255/255 · Phases 475E–G

Room reached 255/255 training cameras in two fresh reconstructions from the same exhaustive matches. Independent audits verified 76,919 landmarks and 657,670 observations in each. Training on the first map reproduced step 255 exactly after a cold restart from 239. All 19 checkpoint tensors and 4,096 × 17 exported PLY fields passed. The recovered training preview remains very blurry. Coverage and recovery are verified. Visual quality remains open. No development or final images were read. The 251-view baseline, native viewer catalog, renderer, defaults and release status are unchanged. Phase 491 has not started.

The original model remains at 251/255. Its 24-view companion shared 20 cameras. Neither [alignment attempt](PHASE475A_D_RESULTS.md) qualified for pose transfer. The new reconstruction imported no poses. All matching used the original training-only features.

## First attempt and expanded matching

The 4,364-pair graph split into 243 and 30 views. Recovering the four tail names alone lost earlier views. The largest model also had 111 of 242 adjacent steps shorter than 0.001 times its RMS camera radius. The disposable SQLite copy independently failed the counter-only check. Its two counters advanced from 5 to 6 and its writer changed from 3053004 to 3050004. The input stayed unchanged. Retain the failure (SHA-256 `95e2a95e824f8e3eadd188af549a282f26e83f25f1581896913d2e9fcf195d74`).

[Expanded matching](PHASE475G_WORKFLOW.md) added 28,021 pairs and preserved all 4,364 previous rows. Independent readback verified both tables, every feature and all 32,385 pairs. 12,365 had nonempty geometry with 3,316,955 correspondences. Receipt `292d75f36ac3a33e82fb4ad44dd2475d4c142b2176aafe8c84865efad55d7e40`. Database `11bf7c7ec6122c542b8997e0bca5fd01704ae22ca0f278c2ae6e45e201e493f6`.

## [Registered geometry](PHASE475A_G_CONTRACT.md)

Each pass began with a fresh copy of that verified graph. Each independently mapped, triangulated and jointly refined a shared PINHOLE camera with fixed principal point. A separate parser checked binary geometry against the original feature indices and recomputed residuals. These are repeats from shared matches. Binary equality across separate reconstructions is not required.

| Map | Cameras | Landmarks | Observations | Mean point error (px) | p95 (px) | Very short steps |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original | 251 | 44676 | 310412 | 0.660194 | 1.869580 | 119/250 |
| First | 255 | 76919 | 657670 | 0.611645 | 1.738753 | 0/254 |
| Repeat | 255 | 76919 | 657670 | 0.611645 | 1.738753 | 0/254 |

The camera-step diagnostic uses sorted filenames and the same 0.001 radius threshold throughout. It supplements the frozen geometric checks. Each row below counts distinct landmarks in the first refined model. Linked landmarks connect to the original cohort. Errors are 95th percentiles in pixels.

| View | Landmarks | Linked | Anchor cameras | First p95 | Repeat p95 |
| --- | ---: | ---: | ---: | ---: | ---: |
| DSCF4973.JPG | 969 | 920 | 162 | 2.0197 | 2.0197 |
| DSCF4974.JPG | 1021 | 934 | 159 | 1.6320 | 1.6320 |
| DSCF4975.JPG | 441 | 345 | 172 | 2.2968 | 2.2968 |
| DSCF4976.JPG | 508 | 426 | 196 | 2.1598 | 2.1598 |

### SHA-256 verification

- Pass 1 registration `4b46eef529509a1451bfa4729ab06365e8e5c34f27931ee0b5b6bf6a1691417e`, refinement `d65b2a2ea5eaf5e7986e9a030b49b56cb480d482d11a7bd91f874abd37252811`, independent audit `9ecfdd86a7cf34e3b48d907fbf77bfc9821dc166f88c4d8d34bdd3a01ee94be3`.
- Pass 2 registration `4ef16edd8b36b1e21f7ea45a43c5ecc4091a0239dce184672bc6313cb99439d7`, refinement `c58b8f566f84da43e29b3aec34ee0c7f12a0dce282b1b8ef980bd6aa98d0514a`, independent audit `faa5b7b6e9005488f6181976eed77d418e373cc9ace84956b0fb02eb9fb67114`.

Both passes had positive observation depths throughout. Maximum discrepancy between stored and independently measured point errors stayed below 2 × 10⁻¹² px. Solver rounding differs between the two reconstructions. Preserve both maps.

## Prepared workflow on Apple M4

The first refined map supplied 4,096 freshly initialized SH0 Gaussians. All 255 corrected v3 training views passed validation at 384 × 256, seed 20402. The largest padded estimate was 283,591 of 2,000,000 interactions with no depth spill. All four supervised commands were fresh. All eight admission samples measured 0% GPU utilization. Minimum worker free memory was 46%. Peak sampled active plus cache was 2,772,893,958 bytes. The shared lease closed.

The uninterrupted run and 239 + 16 restart covered the same 255 cameras in order with edits at 120 and 240. Checkpoint bytes, all tensors, final loss (0.1951637268), descriptor and float preview matched. The recovered train-0251 (DSCF4973.JPG) render used 131,648 interactions. Its PNG and decoded RGB passed independent readback. The 255-update render lacks recognizable room detail. This short run tests recovery and export. It establishes no image-quality gain.

| Evidence | SHA-256 |
| --- | --- |
| Preparation | `c25a666978e5635f4627144cecb6aa0b2fe5b5f5772d73f449c9b0ee8c79bec6` |
| CPU preflight | `b813f4a499edb00bb7220c64dbb59c5665fca41c845467b9cb676d66f93ab93c` |
| Native workflow | `473de85722ae162a03f43c6536b46b45739f41c43dabed7ff017cba0594e080f` |
| Checkpoint | `3d2bc2445e73f087a725351f231e3893b06d1581e367627a3038f557d1f82569` |
| Preview PNG | `4e79bbe93ea783b316b5c0a3c05f5fdf2c4e22bd264c8b36464e594fdfa1f7eb` |
| Decoded RGB | `e5bcdbeb30b566bd8947bba5a09039b6396e7b440ac7c4efcd5f047d63e52c26` |
| PLY | `40558b24306635627b956fb275a38ea622e0a78c185e735982f1d87f33c4c7ec` |
| Export audit | `f3bf132f33352b928751297ffdf02db68eed8c5f26df621aaac6204ee206777e` |

## Reproduction

Use the [original controls and matching procedure](PHASE475A_D_RESULTS.md), [geometry contract](PHASE475A_G_CONTRACT.md) and [replay contract](PHASE475G_WORKFLOW.md). Run phase475_exhaustive.py on a fresh copy of the authenticated 4,364-pair candidate. Run phase475_reconstruct.py with 475E on the exhaustive database and 475F on its verified receipt. Repeat in new directories. Run audit_phase475_room.py on each pair of receipts. Use prepare_phase475g_room.py with the first passing audit, then run_phase475g_workflow.py with the pack directory, report and audit SHA-256 values in ROOM475_PACK, ROOM475_PACK_SHA and ROOM475_AUDIT_SHA. Review --cpu-preflight before supplying ROOM475_PREFLIGHT, ROOM475_PREFLIGHT_SHA and --attest-m4 on the authorized host. Verify the fresh export using verify_phase475g_ply.py --create. Keep payloads local.

## Decisions

- 475E · REJECTED. The first graph split and failed the copy check. Retain both models.
- 475D2 · PASS. Verified every training pair and retained all original matches.
- 475E · PASS. Registered 255 cameras in one connected reconstruction.
- 475F · PASS. Refined all views and 76,919 landmarks together.
- 475G · PASS. Room reached 255/255 training cameras in two fresh reconstructions from the same exhaustive matches. Independent audits verified 76,919 landmarks and 657,670 observations in each. Training on the first map reproduced step 255 exactly after a cold restart from 239. All 19 checkpoint tensors and 4,096 × 17 exported PLY fields passed. The recovered training preview remains very blurry. Coverage and recovery are verified. Visual quality remains open. No development or final images were read. The 251-view baseline, native viewer catalog, renderer, defaults and release status are unchanged. Phase 491 has not started.
