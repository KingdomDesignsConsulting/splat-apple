# Room reconstruction integration · Phases 461–475

Scope is the registered training subset on the qualified M4. Freeze the original Phase 326 sparse map, the Phase 358 training-only protocol and step-121 geometry, and the directional Phase 380 sampler. Preserve all prior receipts and defaults. Authorize only registered staged training pixels. No development, final, unregistered or replacement source reads. Never promote the incomplete original map. The pipeline must fail on inconsistent identity or missing evidence.

1. 461 define the workflow and review dependencies.
2. 462 verify role partition and immutable sparse geometry (251/255 training views, 44,676 points).
3. 463 independently re-estimate training poses from stored 2D–3D observations without seeding the solver with archived poses. Require every registered camera to agree in orientation within 1 degree, at least 90% positive depths and median reprojection error at most 3 native pixels per camera. Preserve the pinned bundle-adjusted poses for training. This checks consistency within the existing map.
4. 464 rebuild all 251 RGB training targets at 384 × 256 and 16 shards.
5. 465 verify deterministic replay, corruption refusal and role boundaries.
6. 466 bind rebuilt pixels and verified warm start to the directional descriptor with fresh optimizer and lineage. Require the exact Phase 380 fixture identity.
7. 467 independently review source, preflight, receipt and GPU allocation.
8. 468 execute fresh reference training through step 241 on the M4.
9. 469 verify independent prefix through 239.
10. 470 recover through the edit at 240 and require exact step 241 state.
11. 471 check training traces, bounds and public corrected preview from the same serial campaign.
12. 472 export the fresh recovered model to PLY and check every SH0 field.
13. 473 compare fresh preview, descriptor and model with approved renderer controls.
14. 474 load the fresh checkpoint and preview into the native viewer and verify the actual view raster.
15. 475 independently audit provenance, failures and resource closure and publish the decision.

Phases 468–471 use one frozen supervisor with four serial jobs. Announce each before its execution or readback. Require exclusive inherited lease, two GPU readings at most 15% spaced at least two seconds, thermal and free memory admission (at least 20%), 4 s settling, 6 GiB cache setting, 13 GiB observed active plus cache limit, two million interactions and replay bound. Preserve incomplete runs and use fresh paths. No performance, new map, held-out quality or deployment claim.
