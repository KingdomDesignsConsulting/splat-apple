# Phases 636–650 · Native qualification and private build checkpoint

This closes the planned Phase 618–650 campaign checkpoint with explicit unexecuted runtime gates. Earlier analysis remains immutable and the signed staged package remains recoverable in private scratch. No production or public release decision was made.

## Renderer and release decisions

The foreground-opacity candidates did not attain the fixed impact gates. Keep both model assets. The viewport-aware 1080p renderer improved all 24 paired CPU views and all four signed training anchors versus the corresponding uniform 1080p routes. The 720p reference still leads. Four 160 × 160 crops were selected by the largest signed clipped-render residual in low-coverage or shell-exposed regions. Clipped allocation lowered mean RGB error versus uniform 1080p by 6.1–17.2% across the four selected crops. The 720p reference scored higher on every crop. Inspection showed a false gray block above the Room chair and a missing diagonal edge and incorrect background colors in Kitchen; both remain visible with viewport-aware allocation. These selected problem regions don't estimate the average quality improvement. Use signed captures as a bounded upgrade, and address missing background support separately.

The first signed 1080p displayed pass rendered the matched scripted route on M4. Total presented slots 2,391 of 2,400. The recorded whole rates range from 35.398 to 36.007 FPS and every 150-slot window exceeded 30, with a low of 34.490. Reverse-order Room admission produced twelve 91–93% readings and launched zero workers. The owner released the lease. Seven later passive samples ranged from 75% to 98%, so no quiet retry was attempted. Phases 638 and 639 were not dispatched. The eight completed native jobs and single zero-worker attempt had independently verified lease intervals, with minimum yield 5.704 seconds. Preserve the GPU safeguards and pending trials.

The clipped-only package and RC2 differed solely in generated Engine.swift and had identical library hashes. The reviewed candidate was copied to a clean working copy and verified from an empty home. Independent checks verified nine signed or pinned payload files, two scene loads, navigation, recovery from a missing library, and the source mapping for 1080p, 720p and 360p. A 4K pacing request was refused. The relocated package passed CPU-only preflight for a scripted two-scene application tour. That tour did not execute. Headless navigation tests do not establish physical interaction responsiveness.

Five signed historical app folders remained byte-identical for their tracked inventory, excluding incidental Finder metadata. Keep private v0.66 RC2 for use. Do not replace it with the candidate until the reverse-order pass and relocated smoke qualification clear. Postpone 60 FPS qualification until after the repeated 30 FPS evidence. No 4K or full-resolution promotion.

## Evidence receipts

| Item | SHA-256 |
| --- | --- |
| Zero-worker native admission | 5178945f31b1e2787b9c1458668e4805257de9fc1421e0124268d4af341c5006 |
| Passive sampling | 77c9cc1b496facb018921fa2f1a58fce1290db9afb8c6de3aeaf1be522105752 |
| 30 FPS scope review | 60f4ffd91c02a071a011877daebba4d7270e8d7f674da7a850e2495206a53d2d |
| Independent native review | 6740a6d8fb9f3afaada3afe81cf6c98e2aa3f43048406059f8faf4007f52efb5 |
| Integrated review | af622dc74e2dd7a7312a6447dbe171caf34e7a56f7e933f6aa048dcb1e1457de |
| Visual crop review | ed9f59db6000ecc0eda1a1fe89b33b606eeaad7cca2ec9a218ca3776c6479fcc |
| Provenance and signature | 0491f1b6c4572a488cceec0312645a7866dbe57f865e1e9aaee1f4e45eb6cafb |
| Relocation | 336c2d22058a0938760274c292cbc40923f413fa2615b31823bef078458f6264 |
| CPU controls | 7c1c5181f632d97f05be464df0a0f4080acc3be1b212a705b8f7465e428d4747 |
| Relocated tour CPU preflight | 0808fbad088bbd171993c1d49289423fb1d09cb407d5cabdbf618c968eb5cd7f |
| Baseline inventory and readback | 68d317b65a6e2321d14ad0f5b88533df64876d9025ccf31cd2a50794484d8c53, de35d6e260afcf4f7b87843ee053b4f1a77fa29a3db3f3ad87f3e518711c7ac0 |
| Build decision | 93642239fffd1dc276738056b1ca984d2408694205fb27343a40ebd337e1890f |

See the [foreground treatment](PHASE618_624_RESULTS.md), [independent visual audit](PHASE625_632_RESULTS.md) and [matched native results](PHASE633_635_RESULTS.md).

## Phase outcomes

- **636 · BLOCKED · GPU CONTENTION.** Reverse-order repeat had twelve 91–93% admission readings. The guard closed without launching. Seven subsequent passive samples were still above the ceiling.
- **637 · PARTIAL · FIRST PASS VERIFIED.** Both packages in both scenes exceeded 30 presented FPS overall and in all complete windows. Repeated 30 FPS qualification remains open.
- **638 · DEFERRED · PREREQUISITE.** Room 60 FPS requires a completed reverse-order 30 FPS repeat and admissible GPU time.
- **639 · DEFERRED · PREREQUISITE.** Kitchen 60 FPS requires a completed reverse-order 30 FPS repeat and admissible GPU time.
- **640 · REVIEWED · REPEAT PENDING.** Verify eight executed jobs, shared-queue bounds and one zero-worker interruption. Speed ranking and repeated cadence remain open.
- **641 · HOLD · CANDIDATE.** Keep the signed viewport-aware renderer in private scratch. Require the remaining repeat and staged runtime smoke test before Build promotion.
- **642 · PASS · DECISION REVIEW.** Reject both opacity assets and identify one acceptable renderer for further qualification. Keep qualified baselines.
- **643 · PASS · VISUAL REVIEW.** Four selected problem crops show less error at 1080p with viewport-aware allocation. Prominent geometry and background defects remain, and 720p still leads on those crops.
- **644 · PASS · PROVENANCE.** Verify both package receipts, signed inventories, four exact model and camera files, and the single source difference in Engine.swift.
- **645 · PASS · RELOCATION.** Reproduce the exact package and verify 350,000 splats and 255 camera poses in each scene in clean scratch.
- **646 · PASS · CPU CONTROLS.** Verify navigation, 1080p/720p/360p mapping, rejected interactive 4K and recovery after a missing-library test.
- **647 · BLOCKED · RUNTIME.** CPU smoke preflight passed for a guarded tour from the relocated app. No GPU tour ran.
- **648 · PASS · PRESERVATION.** Verify all five historical signed app trees and the scope of lease release. No historical build changed.
- **649 · HOLD · BUILD.** Keep v0.66 RC2 as the playable app. Do not install the held candidate.
- **650 · REVIEWED · CAMPAIGN CHECKPOINT.** Record all 33 phase dispositions. Resume the reversed 1080p pass when the shared GPU admits it, then qualify the relocated entry point and evaluate the stretch targets.
