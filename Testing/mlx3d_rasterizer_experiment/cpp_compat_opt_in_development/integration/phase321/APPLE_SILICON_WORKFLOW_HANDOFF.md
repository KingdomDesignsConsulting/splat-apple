# Apple Silicon workflow handoff

## Phase 666 · Living Room in the private three-scene preview

Private `0.66-rc5-preview` adds the expanded 147,442-splat Living Room and 248 poses as a third selectable free-flight scene. In the guarded 720p native tour, Living Room displayed 120/120 frames at 30.10 FPS, Kitchen 120/120 at 29.67 FPS and Room 119/120 at 29.73 FPS. The signed preview was installed beside all seven earlier builds. Source blur and gaps in coverage remain visible. [Phase 666 qualification](https://github.com/KingdomDesignsConsulting/splat-apple/blob/3931055026879b5c6c1adcaef15abc7f8010dee7/Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration/phase291_320/PHASE666_RESULTS.md)

## Phases 674–700 · Qualified private Living Room RC6 preview

The 27-phase campaign verified 20,215 additional original-world localization landmarks and passed 10/12 known pose controls. Full-world matching increased peak geometric support in the 20 remaining flythrough frames from 33 to 40 inliers, short of the fixed 50-inlier floor. The four accepted poses remain the sole matched samples. CPU incremental appearance fitting preserved all 147,442 positions and 248 cameras, with independent incremental-training-control improvements. The frozen fitted model also improved pooled PSNR from 14.74 to 15.30 dB on the four previously accepted flythrough samples, with gains in SSIM and coverage. The staged build passed independent signature, entry, relocation and parser checks. The shared GPU admitted the separate native tests, and the three-scene 720p tour displayed 119/120 Room frames, 120/120 Kitchen and 120/120 Living Room frames. Living Room displayed 29.75 FPS. The signed private `0.66-rc6-preview` was installed beside all eight earlier builds, which were verified after installation. Source blur, incomplete coverage, and the 20 unavailable flythrough poses remain open. [Phase 674–700 results](https://github.com/KingdomDesignsConsulting/splat-apple/blob/7447f88598a210a784eaa653e4a2417fa009ca59/Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration/phase291_320/PHASE674_700_RESULTS.md)

## Phase 673 · Living Room bridge and tracking fusion

Bridge-assisted anchors increased the fixed fusion-control result from 6/12 to 7/12. The seventh pose also passed with bridge-aware descriptors alone, so the fixed complementary-recovery gate did not open. The flythrough was left sealed for this arm. Existing scored coverage remains 4/24. [Phase 673 results](https://github.com/KingdomDesignsConsulting/splat-apple/blob/45d0621e1295d2a7c018083f6c48e69ffbb43407/Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration/phase291_320/PHASE673_RESULTS.md)

## Phase 672 · Living Room landmark support for camera matching

Adding intermediate training views as descriptor references improved the fixed known-pose gate from 9/12 to 10/12 without changing the world map. The CPU retest recovered no additional flythrough poses. Thirteen of the 20 targets lacked 50 candidate pairs and the other seven lacked 50 valid inliers. Existing 4/24 paired scores were preserved. [Phase 672 results](https://github.com/KingdomDesignsConsulting/splat-apple/blob/3b30095c2ce502446295fbcdf00fd809987fab87/Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration/phase291_320/PHASE672_RESULTS.md)

## Phase 671 · Living Room flythrough camera matching

The independent-anchor method improved the known-pose control result from 4/12 to 6/12. Its CPU retest preserved all four Phase 670 poses and recovered no additional samples. Seventeen of the 20 unscored targets lacked a qualified anchor. The remaining three failed the tracking or pose gate. Existing paired scores remain the current flythrough evidence. [Phase 671 results](https://github.com/KingdomDesignsConsulting/splat-apple/blob/4c6a097e892a470061a3804151f1d1d5b385e241/Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration/phase291_320/PHASE671_RESULTS.md)

## Phase 670 · Living Room flythrough camera matching

Independently localized short-hop neighbors increased scored Living Room coverage from 2/24 to 4/24 on the same frozen flythrough. Both Phase 669 comparisons reproduced exactly. On the four qualified frames, pooled PSNR was 12.10 dB for the seed and 14.74 dB for the Phase 665 fit. Twenty samples remain without qualified poses. The work ran on CPU. [Phase 670 results](https://github.com/KingdomDesignsConsulting/splat-apple/blob/60667576c5430c7a6ae74efd80ac163f6f4cff49/Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration/phase291_320/PHASE670_RESULTS.md)

## Phase 669 · Living Room temporal flythrough localization

Bounded short-range landmark tracking cleared its known-pose gate and increased measurable Living Room flythrough coverage from 1/24 to 2/24. The Phase 665 fit improved pooled PSNR from 11.73 to 14.92 dB on those two adjacent frames. The remaining 22 frames still lack qualified poses. Tracking and scoring ran on CPU. [Phase 669 results](https://github.com/KingdomDesignsConsulting/splat-apple/blob/c5fd4783d282070fc16319980ee3aa8212a9a287/Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration/phase291_320/PHASE669_RESULTS.md)

## Phase 668 · Living Room flythrough qualification

The unchanged training gate passed at 9/12 known poses with every sanity check. The separate 24-frame flythrough localized one sampled pose and rejected 23. The Phase 665 fit improved the paired score for the localized frame. Coverage remains too sparse to assess appearance across the flythrough. [Phase 668 results](../phase291_320/PHASE668_RESULTS.md)

## Phase 667 · Living Room flythrough localization

All-camera reference retrieval improved train-only pose acceptance from 2/12 to 7/12. All seven accepted poses met the sanity checks. The fixed requirement is 8/12, so the separate 24-frame flythrough stays sealed and image quality remains unscored. [Phase 667 evaluation](https://github.com/KingdomDesignsConsulting/splat-apple/blob/743842a77e0d25780f2d4306659fbd9776156d75/Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration/phase291_320/PHASE667_RESULTS.md)

## Phases 615–617 · Background contribution and color

The visibility audit found that high-error pixels had more background shell contribution and lower coverage in both scenes. A small shell color pilot improved shell-heavy regions, but the broader multi-camera correction fell short of the pre-set thresholds. Keep private v0.66 RC2 and the 720p visual reference. Next isolate weak foreground coverage using calibrated multi-view support and paired renders. Use the Phase 612 viewport-aware planner as the separate 1080p comparison. [Visibility audit](../phase291_320/PHASE615_RESULTS.md) · [Color pilot](../phase291_320/PHASE616_RESULTS.md) · [Multi-camera result](../phase291_320/PHASE617_RESULTS.md)

## Phases 651–655 · 1080p preview and opacity diagnosis

Private `0.66-rc3-preview` passed repeated scripted 1080p presentation above 30 FPS in both scenes and a relocated 720p integrated tour. Both prior app baselines and scene assets remain usable. The Room wall and Kitchen diagonal tests did not yield an accepted repair. Kitchen layer tracing confirmed rear color in the bulldozer and table. The sealed localized opacity treatment passed CPU training-view gates and remains next for native quality and free-flight evaluation. [Preview evidence](../phase291_320/PHASE651_RESULTS.md) · [Opacity pilot](../phase291_320/PHASE655_RESULTS.md)

## Phase 650 campaign checkpoint

Both foreground-opacity fits fell short. Viewport-aware 1080p improves the matched native images and retains 720p pixel parity, while 720p remains the fidelity reference. Both scenes exceeded 30 actual presented FPS in the first scripted pass. The reverse-order pass hit sustained GPU contention and started zero workers. Keep private v0.66 RC2. Resume the reversed pass, relocated tour and then the 60 FPS stretch tests under the shared guard. [Campaign dispositions](../phase291_320/PHASE636_650_RESULTS.md)

## Phases 612–614 · Rendering coverage and geometry

The viewport-aware planner improved all four matched 1080p images on native M4. The 720p captures still score higher on those views. The depth sweep improved reserved training patch agreement, and the one-splat relocation test lowered rendered scores for both scenes. Keep the current app and use the native planner for the next quality comparison. Check which splats actually contribute to each remaining defect before testing changes to surface coverage and appearance in separate matched experiments. [Phase 612](../phase291_320/PHASE612_RESULTS.md) · [Phase 613](../phase291_320/PHASE613_RESULTS.md) · [Phase 614](../phase291_320/PHASE614_RESULTS.md)

## Phases 601–610 · 1080p Flight RC2

Private v0.66 RC2 defaults to 1080p for Room and Kitchen. Signed M4 offscreen draws reached 150.90 and 146.51 FPS with byte-identical captures versus RC1. The display stayed locked, so 30 and 60 presented FPS remain pending. Both scenes produced 4K offscreen frames, with significant coverage and quality losses under the current work cap. Keep 4K experimental and 720p available. [Signed benchmark and qualification record](../phase291_320/PHASE601_610_RESULTS.md).

## v0.65 RC1

Splat Apple 0.65 RC1 is installed privately and verified at both resolutions offscreen. The selected 640-pixel fits improve the 51-view training comparison, with pooled PSNR gains of 0.726 dB in Room and 1.084 dB in Kitchen over the v0.6 base. Sustained displayed 720p at 30 FPS and final v0.65 signoff remain pending an unlocked display. [Model selection](../phase291_320/PHASE586_590_RESULTS.md) · [Flight results](../phase291_320/PHASE591_600_RESULTS.md)

## Phase 565 · v0.65 checkpoint

Room development eligibility remains blocked by spatial coverage. The wide 720p taper reduced visible seams but lost 0.06–0.26 dB across four training views and increased draw time, so it remains experimental. The bounded Metal learner matched CPU tolerances and passed exact fresh replay and cold restart on M4. Phase 566 starts with higher-resolution training preparation. The sustained displayed 30 FPS target remains a later qualification. [Visual evidence](../phase291_320/PHASE556_560_RESULTS.md) · [Metal training evidence](../phase291_320/PHASE561_565_RESULTS.md)



## Phase 550 · Interactive 0.6

Private Splat Apple 0.6 (550) added native free flight, orbit and 255 captured camera poses per scene. The installed viewer presented Room at 29.76 FPS and Kitchen at 29.80 FPS at 1280 × 720 on the test M4, above the 15 FPS target on short paths. Keep 640 × 360 available. Both 350,000-splat models improved the four matched training views. Reflections, close-ups and weakly observed surfaces remain limited. No held-out quality or public release claim. [Evidence and limitations](../../../../../Native/Flight/RESULTS.md) · [Viewer controls](../../../../../Native/Flight/README.md)

## Phase 500 · Private M4 review

The private M4 viewer reproduced both installed renders and all eight recorded previews. The 4,096-point PLY matched the archived export. Room retained 255/255 training cameras, but the development screen missed spatial coverage at 25% and in the stable subset. Two runs reproduced all 765 training frames each. The 6,144-point model recovered exactly. Host checks shifted training spikes. Wide preview p99 varied 11.9%, above the 10% tolerance. QHD exceeded both limits and was never dispatched. No kernel, model, dependency, default or release was promoted. [Warmups](../phase291_320/PHASE494_RESULTS.md) · [Host checks](../phase291_320/PHASE495_RESULTS.md) · [Room support and quality](../phase291_320/PHASE496_497_RESULTS.md) · [Population](../phase291_320/PHASE498_RESULTS.md) · [Renderer tails](../phase291_320/PHASE499_RESULTS.md) · [Private readiness](../phase291_320/PHASE500_RESULTS.md)

## Phase 493 · M4 benchmark review

Phase 491 removed three observer reload warnings and reproduced both Room checkpoints and previews. Phase 492 verified 192 synchronized M4 updates. Kitchen consistently ranked raster backward first. Room’s active-state worker spread was 1.10367× against the 1.10× limit, so its timing remains inconclusive. Phase 493 compared external source designs. No external speed comparison qualified. [491 observer](../phase291_320/PHASE491_RESULTS.md) · [492 measurements](../phase291_320/PHASE492_RESULTS.md) · [493 decision](../phase291_320/PHASE493_RESULTS.md)

## December 14 · Research reconciliation

Review flight quality with the owner before assigning a new version. Investigate low-support surfaces, calibrated view-dependent appearance and close-up clipping with held-out evidence. Room development scoring still requires rank 300 support and 15/15 approved poses. Keep 451–460 last, share the GPU between guarded runs and announce each phase. No public release or package promotion.

At 475G, two mechanisms were established within tested limits, six have partial evidence, two comparisons remain open, nine require specific evidence and one depends on different hardware. [All 20 technology research decisions](../phase291_320/TECHNOLOGY_RESEARCH_RECONCILIATION_2026-12-14.md)

The branch carries the opt-in corrected v3 workflow and a separate experimental v4 directional-mean trainer. The qualified package environment is Apple M4, macOS 26 arm64 and CPython 3.13. GitHub holds the exact source, contracts and source-safe verification. Original inputs, logs, checkpoints, PNGs and wheels remain private on the host.

[Open qualification roadmap](APPLE_SILICON_QUALIFICATION_ROADMAP.md)

## Qualified scope

- **Preparation and install.** The packer reproduced the complete 255-view Kitchen target store. Two builds of the v4 offline wheel matched, 67 CPU tests passed, and installed processes reproduced an active update, exact restart, and corrected preview. PLY export preserved every bit of all five SH0 parameter fields. [Installed v4](../phase291_320/PHASE371_INSTALLED_DIRECTIONAL_RESULTS.md)
- **Directional accuracy.** Independent Kitchen and Room fixed-forward witnesses passed integrated loss and signed gradient checks, including a second active Room row. RGB and unaffected gradients matched byte for byte. [Integrated gradients](../phase291_320/PHASE375_INTEGRATED_DIRECTIONAL_VJP_RESULTS.md)
- **Recovery and bounds.** Kitchen recovered exactly at step 600 across five edits and two sampler wraps, with 19 directional updates. Room recovered at step 241 across two edits, with 52 directional updates. Both corrected previews reproduced. Step 601 and replay visits above two million refused publication. [Kitchen](../phase291_320/PHASE376_DIRECTIONAL_FULL_BUDGET_RESULTS.md) · [Room](../phase291_320/PHASE380_DIRECTIONAL_ROOM_RESTART_RESULTS.md) · [Replay budget](../phase291_320/PHASE378_DIRECTIONAL_VISIT_BOUNDARY_RESULTS.md) · [Operator recovery](../phase291_320/PHASE360_CORRECTED_RUN_RECOVERY.md)

Phase 382 independently verified exact loss, RGB, five gradients, 19 optimizer/checkpoint tensors and full checkpoint bytes through one active and one ordinary Kitchen update with the projection fork. [Optimizer readback](../phase291_320/PHASE382_FORK_OPTIMIZER_RESULTS.md)

## Performance decisions

The matched v4/v3 median was 1.00471× on the ordinary camera and 1.05217× on the active camera. The device worklist produced exact plans and gradients and ran slower than the host plan in both captures. Complete renderer compaction preserved the exact frames and gradients and cost 0.861× in Kitchen and 1.695× in Room, failing the two-scene cost gate. [Matched updates](../phase291_320/PHASE374_DIRECTIONAL_THROUGHPUT_RESULTS.md) · [Worklist](../phase291_320/PHASE377_DIRECTIONAL_MECHANISM_RESULTS.md) · [Compaction](../phase291_320/PHASE373_COMPACTION_COST_RESULTS.md)

The isolated shared-projection prototype passed exact native RGB and all five gradients in six cases. Its paired synchronized VJP ratios ranged from 0.905× to 0.981× on the measured cases. [Projection reuse](../phase291_320/PHASE381_PROJECTION_FORK_RESULTS.md)

Phase 383 verified exact Room cold continuation from step 237 to 241 against uninterrupted v4 and the archived Phase 380 endpoint. Projection reuse failed its full-step cost gate on active Kitchen (0.98706× vs 0.98×). Active Room and both ordinary cases passed. Projection reuse stays experimental. The next performance investigation is a complete-step Kitchen v4 profile. [Qualification and disposition](../phase291_320/PHASE383_PROJECTION_QUALIFICATION_RESULTS.md)

The earlier elapsed and numerical gates in Phases 332 and 349 remain recorded as failures. Broader reconstruction and Apple Silicon hardware qualification require their own evidence. Native experiments used the machine-wide serial lease and the 15% admission ceiling. [Chronological experiment ledger](EXPERIMENT_LEDGER.md)

## Overnight qualification

Phase 384 profiled exact v4 updates in Kitchen and Room. The isolated loss and image VJP ranked first in every tested state. The next target is a loss implementation with exact outputs and a measured complete-step benefit. Phase 385 verified installed v4 recovery from the authenticated fork prefix, exact PLY parameter export and corrected preview on the Room fixture. The linked report records the scope, resource checks and Room development-evaluation prerequisites. [Overnight results](../phase291_320/PHASE384_385_OVERNIGHT_RESULTS.md)

Phase 386 found that immutable Gaussian-filter reuse preserved exact training state and missed the material complete-step cost gate in all four states. Separately fenced loss attribution puts the grouped convolutions and their input VJPs ahead of filter creation as the next investigation. [Phase 386 results](../phase291_320/PHASE386_LOSS_WORK_RESULTS.md)

Phase 387 passed exact convolution adjoint and full-update parity and the two-scene cost gate. The next qualification is sustained training and cold recovery, with the candidate restricted to the fixed-target experimental path. [Phase 387 qualification](../phase291_320/PHASE387_THREE_LANE_LOSS_RESULTS.md)

Phase 388 verified the frozen three-lane loss candidate through an uninterrupted Room run and a cold 117→241 continuation across both edits. Both endpoints matched the genuine v4 checkpoint and corrected preview exactly. Preserve the candidate as experimental for longer paired and installed-workflow qualification. [Sustained recovery qualification](../phase291_320/PHASE388_COMPACT_LOSS_RESTART_RESULTS.md)

The compact-loss candidate passed sustained paired training on Kitchen through step 600 and Room through step 241, with exact v4 endpoints. Median paired training-time savings were 5.06% and 7.75%, respectively, with a wider Room two-pair spread. Phase 390 qualifies the private opt-in `0.5.0.dev390` CLI for the tested installed Room resume, PLY export and corrected preview. The stock entry and broader installed envelope retain their own scope. [Sustained comparison](../phase291_320/PHASE389_PAIRED_LOSS_TRAINING_RESULTS.md) · [Installed qualification](../phase291_320/PHASE390_INSTALLED_COMPACT_LOSS_RESULTS.md)

## Room time-to-quality prerequisite

Phases 391 and 391B localized 13 of 15 development views on the fixed 251-camera training map. The two remaining failures are correspondence consensus at metadata rank 194 and inlier coverage at rank 300. Close both under the original thresholds before assembling the development companion or running the quality comparison. The Phase 392 CPU assembler passed training preflight and refused the incomplete receipt. Bind its provenance checks to the recovery receipt before admitting a complete run. Keep all 41 final views sealed. [Result and next decision](../phase291_320/PHASE391B_ROOM_DEV_FALLBACK_RESULTS.md)

Phase 391C held Room at 13 of 15, with deficient inlier count at rank 194 and spatial support at rank 300. Pause Room scoring and use Kitchen as the next scene. A CPU-only preflight authenticated the 12 existing Kitchen development poses against the 640×480 v4 fixture. Freeze and prepare a development-only Kitchen comparison before seeking a GPU worker. [Room decision and next gate](../phase291_320/PHASE391C_ROOM_DEV_TARGETED_MATCHING_RESULTS.md) · [Kitchen preflight](../phase291_320/PHASE392_KITCHEN_DEV_METADATA_PREFLIGHT.md)

Phase 392 has an authenticated Kitchen development companion and frozen native training and scoring runners. The first training campaign stopped at three exact workers due to GPU admission. Preserve that evidence and start a fresh six-worker comparison when the queue permits. Admit scoring separately after all six archives independently pass. [Attempt 1](../phase291_320/PHASE392_KITCHEN_TIME_TO_QUALITY_ATTEMPT_1.md)

Phase 392 passed the 640×480 Kitchen time-to-quality gate on the frozen seed-20402 fixture, with a 6.33% median paired reduction to the shared step-240 development quality. The later common-budget sample scored lower than the earlier v4 sample along the same trajectory. Use a separate frozen Kitchen initialization for the next qualification. Room remains blocked on development localization. [Complete Phase 392 evidence](../phase291_320/PHASE392_KITCHEN_TIME_TO_QUALITY_RESULTS.md)

Phase 396 raised Room to 14 of 15 accepted development poses on the same frozen map. Rank 300 remains blocked on distributed inlier support. Train-only projected geometry supports a separate multiview track audit. Preserve all accepted poses and continue to withhold Room time-to-quality scoring. [Phase 396 readback](../phase291_320/PHASE396_ROOM_RANK194_TRAINING_POSE_POOL_RESULTS.md)

Phase 397 found insufficient distributed support from the registered one-hop training feature graph. Room remains at 14 of 15 development poses. Continue Room recovery only with a distinct source of spatial evidence. [Feasibility closeout](../phase291_320/PHASE397_ROOM_RANK300_ONE_HOP_FEASIBILITY_RESULTS.md)

Phase 393 replicated Kitchen time-to-quality on seed 20403. It reached the shared step-240 threshold 6.76% sooner by paired median. Phase 394 qualified repeated installed corrected preview on two Kitchen and two Room training cameras at two raster sizes per scene. Phase 395 preserved exactness and missed its full-step gate against the existing compact-loss control. [Kitchen replication](../phase291_320/PHASE393_KITCHEN_SECOND_SEED_RESULTS.md) · [Renderer coverage](../phase291_320/PHASE394_RENDERER_COVERAGE_RESULTS.md) · [Direct RGB decision](../phase291_320/PHASE395_DIRECT_RGB_PULLBACK_RESULTS.md) · [Non-M4 portability proposal](../phase291_320/NON_M4_WORKFLOW_PORTABILITY_PROPOSAL.md)

Phases 398–399 isolated Kitchen's tile partials as the leading raster substage, while Room still favors loss. Phase 400 verified 1,024 mixed-scene installed frames. The first non-M4 gate remains a proposal. [Raster substage](../phase291_320/PHASE399_RASTER_BACKWARD_PROFILE_RESULTS.md) · [Mixed-scene soak](../phase291_320/PHASE400_RENDERER_SOAK_RESULTS.md)

Phases 401 and 402 passed exactness and cost on four fixed training states. Keep the route experimental pending sustained and installed workflow evidence. Room development scoring remains blocked by rank 300. [Kitchen](../phase291_320/PHASE401_KITCHEN_SUBGROUP_LIVENESS_RESULTS.md) · [Room](../phase291_320/PHASE402_ROOM_SUBGROUP_LIVENESS_RESULTS.md)

## Phase 403 sustained Kitchen qualification

Six fresh workers passed exact recovery and preview on Kitchen seed 20402. Median paired instrumented training time fell 12.93%. Proceed to isolated CPU packaging only. Phase 390 remains the installed control. [Phase 403 audit](../phase291_320/PHASE403_KITCHEN_SUSTAINED_TILES_RESULTS.md)

## Phase 405 installed Room

Phase 405 qualified the private opt-in 0.5.0.dev404 subgroup trainer for installed M4 Room continuation from step 117 to 241, five-field PLY and corrected preview. Phase 390 remains the installed compact-loss control. See Phase 406 below. [Evidence and decisions](../phase291_320/PHASE405_INSTALLED_SUBGROUP_TILES_RESULTS.md)

## Phase 406 installed Kitchen

Phase 406 passed a fresh installed Kitchen run on seed 20403. The opt-in subgroup trainer used its candidate kernel in all 600 backward calls and matched the complete step-600 checkpoint from all six Phase 393 controls. The subsequent fixed-state comparison is recorded below. [Result and scope](../phase291_320/PHASE406_INSTALLED_KITCHEN_RESULTS.md)

## Phase 410 Kitchen and Phase 411 Room

Phases 407–411 identified loss and image VJP as the leading cost and qualified an experimental 11-tap forward filter on four fixed M4 states. Median paired complete-step time fell 20.87% to 30.06% with exact checkpoints. Phase 412 tested the sustained interval separately. [Evidence and five-phase review](../phase291_320/PHASE410_411_FILTER_COST_RESULTS.md)

## Phases 412–416 · Private fixed-filter verification

Phases 412–416 qualified the opt-in fixed forward filter on M4. The median paired instrumented training interval fell 19.30% on prepared Kitchen seed 20402. Private 0.5.0.dev414 reproduced Room recovery, export and preview and the complete fresh Kitchen seed 20403 checkpoint. Installed checks establish parity only. See the subsequent profile and campaign review below. [Review and evidence](../phase291_320/PHASE416_INSTALLED_KITCHEN_FILTER_RESULTS.md).

## Phases 417–450 · Performance, quality and scale

Phases 417–450 closed with the private dev414 package unchanged. The two-bank tile change missed its cost target. The new filter gradient passed four fixed-state tests and exact Kitchen and Room recovery. The sustained comparison and both Kitchen time-to-quality comparisons exceeded their timing spread limits. Room remains at 14/15 development poses with all 41 final views sealed. The installed renderer matched 12,288 frames across three schedules. Physical row simulations passed up to 57,344 rows on one Room camera using repeated 4,096-row fields. Learned training density remains unchanged. [Review and evidence](../phase291_320/PHASE450_CAMPAIGN_CHECKPOINT.md).

The private M4 viewer verified eight archived previews. The signed native command also rendered fresh Room and Kitchen controls with exact float, PNG, decoded RGB and AppKit view matches.

[Phase 490 closure](../phase291_320/PHASE490_CLOSURE_RESULTS.md)

## [Phase 475G · Room 255/255](../phase291_320/PHASE475E_G_RESULTS.md)

Room reached 255/255 training cameras in two fresh reconstructions from the same exhaustive matches. Independent audits verified 76,919 landmarks and 657,670 observations in each. Training on the first map reproduced step 255 exactly after a cold restart from 239. All 19 checkpoint tensors and 4,096 × 17 exported PLY fields passed. The recovered training preview remains very blurry. Coverage and recovery are verified. Visual quality remains open. No development or final images were read. The 251-view baseline, native viewer catalog, renderer, defaults and release status are unchanged.

## Earlier Phase 475 · Registered Room integration

The registered Room workflow rebuilt 251 training images twice, verified poses against the existing sparse map and started from qualified step-121 geometry with fresh optimizer state. Recovery from step 239 reproduced step 241 exactly across 19 tensors, PLY and preview. Original map coverage remains 251/255. No held-out images were read. [Preparation](../phase291_320/PHASE461_467_RESULTS.md) · [Training and display](../phase291_320/PHASE468_475_RESULTS.md)

Review flight quality with the owner before assigning a new version. Investigate low-support surfaces, calibrated view-dependent appearance and close-up clipping with held-out evidence. Room development scoring still requires rank 300 support and 15/15 approved poses. Keep 451–460 last, share the GPU between guarded runs and announce each phase. No public release or package promotion.
