# Phase 391C Room development matching results

**The Room development gate failed at 13 of 15.** Neither remaining localization passed on the fixed 251-camera training map. All 13 poses accepted before Phase 391C were preserved. The original 255-training-view map qualification remains incomplete.

| Metadata rank | Frozen policy | Inliers / selected pairs | Inlier ratio | p95 reprojection | Inlier cells | Missed checks |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| 194 | Strict descriptor ratio and consensus | 49 / 222 | 22.07% | 3.521 px | 5 | Count and ratio |
| 194 | Stronger neighbor consensus | 47 / 186 | 25.27% | 3.490 px | 5 | Count |
| 300 | Cell-balanced global mutual | 33 / 104 | 31.73% | 2.816 px | 2 | Count and coverage |
| 300 | Cell-balanced local mutual | 45 / 141 | 31.91% | 3.932 px | 1 | Count and coverage |

Every method used the same 72 registered neighbors as its parent rejection and all selected pairs entered the unchanged pose evaluator. The four pools spanned 16, 15, 6 and 6 query cells before estimation. For rank 300, 30 inlier query-landmark pairs were common to both methods, and 30 of 33 global-method inliers were in the same cell as all 45 local-method inliers. The policy changed correspondence selection and left rank 300's support concentrated. For rank 194, stronger consensus cleared the 25% ratio and fell three inliers short of 50. These trials do not establish whether another matcher or a training-only map repair can recover the views.

Phase 391C restaged only the two rejected development images. Across Phases 391, 391B and 391C there were 20 staging reads over 15 distinct development views, zero source training-image reads and zero final-image reads. All 41 Room final roles stayed sealed. The database and model identities were verified before and after the native CPU run, which used no GPU worker.

## Decision

Keep Room time-to-quality on hold and retain the full 15-view pose gate. The Phase 392 Room assembler refused the authenticated 13-view composite before creating output or accessing its image directory. Defer additional Room matching sweeps. Any future Room recovery should target distributed training-only landmark support for rank 300 and use a separately frozen protocol to test whether stronger descriptor evidence increases rank 194's inlier count at the same ratio threshold.

Use the Phase 392 Kitchen metadata PASS to prepare the next development-only time-to-quality gate. The 12 fixed Kitchen development poses reconcile exactly with the present 640×480 fixture. Freeze the scoring and timing protocol and authenticate a Kitchen development target pack before admitting native work under the shared serial lease and 15% ceiling. This turn produced no training quality scores.

## Evidence

The policy and source were frozen at `2fd6b669b350a174395f277dc0194d551095698f` before opening the two images. The native run exited with code 1 for the unmet gate. The independent audit rederived every verdict from the four private archives, verified their landmark coordinates against the immutable binary map and reproduced the reported reprojection errors from the raw poses and masks. Its private NPZ files preserve the full ordered PnP inputs, raw inlier masks and raw pose estimates for all four attempts.

| Evidence | SHA-256 |
| --- | --- |
| Native composite | `25bc9e99efd0926f7d4b0462f654f54a87cba52df3742499125a2ad04eee5633` |
| Native log | `aab50eceb64c10ec63568ab47ad827d1748e49468b171e39dd43c71841498188` |
| Rank 194 strict consensus | `1fdd834a60ac7cc6f2093ceb707e0a7460aae52c16c3d2840bbb561b61339f2c` |
| Rank 194 stronger consensus | `25de64b75a6d486c13ee83ab8ad075a3fe24afff31d676c0d31b11d46f3f0c81` |
| Rank 300 global mutual | `d0ce67a6f3b9f895f17c6cd3332133ec24a892bbcbb057a2cce7eb819c271573` |
| Rank 300 local mutual | `6d9f8aafc344762b2b588221e4582c642f44a941d915e0e4b33092d925977091` |

[Frozen matching contract](PHASE391C_ROOM_DEV_TARGETED_MATCHING_CONTRACT.md) · [Phase 391B result](PHASE391B_ROOM_DEV_FALLBACK_RESULTS.md) · [Kitchen preflight](PHASE392_KITCHEN_DEV_METADATA_PREFLIGHT.md)
