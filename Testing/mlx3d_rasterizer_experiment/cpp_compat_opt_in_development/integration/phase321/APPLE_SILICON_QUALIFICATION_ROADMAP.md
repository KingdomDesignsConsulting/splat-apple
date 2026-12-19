# Apple Silicon qualification roadmap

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

## Photorealism first · Phase 611 onward

Improve Room and Kitchen at the captured views and during free flight. Start with matched 720p and 1080p crops on the existing training image references. The most urgent visible defects are block boundaries, gaps, soft glass and furniture edges in Room, and speckling, weak background geometry and unstable highlights in Kitchen. Keep 720p as the image-quality reference while improving 1080p coverage. Retain sustained 1080p at 30 FPS as an application constraint and use 60 FPS and higher resolutions after the visual results justify them.

The first 1080p fidelity review favored viewport-aware bounds over the current uniform work clamp. The narrow, compensated rim fade reduced the corrected straight-edge proxy by 14.4% against the clipped comparator while SSIM fell 0.0039, so keep it experimental. Photo-fit residuals are concentrated in a minority of pixels and associated with weak depth support. Next confirm the viewport-aware candidate in native captures and test localized multi-view geometry refinement before choosing another build.

1. **Rendering coverage.** Isolate viewport-aware footprint budgeting from smooth elliptical termination. Compare identical scene files, camera paths and work limits. Review edges, coverage, per-view scores and timing before selecting a native candidate.
2. **Geometry.** Diagnose unsupported surfaces and missing background structure with training-only multi-view depth and color agreement. Compare localized refinements in the worst affected regions while preserving the complete Room training map.
3. **Appearance.** Test regularized view-dependent color on the selected geometry, with matched constant-color controls. Prioritize glass and highlights in Room and coherent plastic and metal appearance in Kitchen.
4. **Evaluation.** Inspect paired images and representative close-up flights. Existing matched scores are training diagnostics. Keep Room development evaluation gated on verified spatial support. Keep all final roles sealed. Judge visually apparent gains and regression risk separately for each scene.

Use bounded M4 tests with the existing shared GPU queue. Keep the installed candidates available for comparison. [Phase 601–610 baseline](https://github.com/KingdomDesignsConsulting/splat-apple/blob/f12e69f875c4d5f61bca31c32e91f03d1f42abd8/Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration/phase291_320/PHASE601_610_RESULTS.md)

## Phases 601–610 · 1080p Flight RC2

Private v0.66 RC2 defaults to 1080p for Room and Kitchen. Signed M4 offscreen draws reached 150.90 and 146.51 FPS with byte-identical captures versus RC1. The display stayed locked, so 30 and 60 presented FPS remain pending. Both scenes produced 4K offscreen frames, with significant coverage and quality losses under the current work cap. Keep 4K experimental and 720p available. [Signed benchmark and qualification record](../phase291_320/PHASE601_610_RESULTS.md).

## Resolution and frame-rate targets after v0.65 RC1

| Output | Target | Evaluation |
|---|---|---|
| 1920 × 1080 | Sustained 30 displayed FPS in Room and Kitchen, then 60 FPS | Repeat longer changing-camera paths on the M4. Measure presentations, missed frames, p95 and p99 intervals, resolved detail and peak memory. Use a 33.33 ms frame budget for 30 FPS and 16.67 ms for 60 FPS. |
| 3840 × 2160 | Full-quality stills first, then measure interactive 4K and work toward sustained 30 FPS | Verify real 4K raster output and compare close-up detail and coverage against the 1080p path. |
| Full resolution | Full native display drawable during interactive use where qualified. Full calibrated source size for reconstruction comparisons. | Report exact pixel dimensions. Preserve the camera field of view or document the crop. Available training inputs in this campaign are 1557 × 1038 for Room and 1558 × 1039 for Kitchen. Larger renders can resolve more of the model, while source texture detail still depends on capture and reconstruction. |

Keep 720p and 360p as selectable fallback modes. For native display resolution use drawable pixels, including the backing scale. Any adaptive resolution mode must report both internal and presented resolution. Keep full-resolution still export available independently of moving-camera rate.

RC1 currently accepts up to 1280 × 720 and retains its 48M projected-area guard. A CPU projection estimate at two training camera anchors per scene gives projected half-extent multipliers of approximately 0.56–0.61 at 720p, 0.43–0.47 at 1080p and 0.25–0.27 at 4K with the unchanged area and 128-pixel footprint caps. These are planning estimates from the current pinned scene models. They do not measure render time or display throughput.

Start with an opt-in 1080p renderer. Improve coverage per unit of work through tighter Gaussian bounds and evaluate explicit level of detail. Profile projection, sorting, compositing and actual presentation before spending GPU time on higher modes. Record resolution, quality and frame timing together on the same paths. Use the existing shared guard and yield between test workers for Triangle Splatting.

## v0.65 RC1

Splat Apple 0.65 RC1 is installed privately and verified at both resolutions offscreen. The selected 640-pixel fits improve the 51-view training comparison, with pooled PSNR gains of 0.726 dB in Room and 1.084 dB in Kitchen over the v0.6 base. Sustained displayed 720p at 30 FPS and final v0.65 signoff remain pending an unlocked display. [Model selection](../phase291_320/PHASE586_590_RESULTS.md) · [Flight results](../phase291_320/PHASE591_600_RESULTS.md)

## Phase 565 · v0.65 checkpoint

Room development eligibility remains blocked by spatial coverage. The wide 720p taper reduced visible seams but lost 0.06–0.26 dB across four training views and increased draw time, so it remains experimental. The bounded Metal learner matched CPU tolerances and passed exact fresh replay and cold restart on M4. Phase 566 starts with higher-resolution training preparation. The sustained displayed 30 FPS target remains a later qualification. [Visual evidence](../phase291_320/PHASE556_560_RESULTS.md) · [Metal training evidence](../phase291_320/PHASE561_565_RESULTS.md)

## v0.65 · Phases 551–600

Improve Room and Kitchen toward photorealism and qualify sustained 1280 × 720 at 30 FPS on the 24 GB M4. Select geometry, appearance and density based on matched evaluation and prescribed flights. Keep actual presentation, timing tails, memory and quality in the acceptance record. Report the net rate and missed presentations. A capped nominal frame rate or a short single-camera path is insufficient for the final claim.

| Phases | Work |
|---|---|
| 551–555 | Verify 0.6, review Room and Kitchen evaluation eligibility, pin matched metrics and motion paths. |
| 556–560 | Diagnose footprint clipping, test smooth termination, tighter visibility bounds and moving output. |
| 561–565 | Use an independent CPU oracle to verify a bounded GPU forward, gradient, update and checkpoint. |
| 566–570 | Prepare authenticated higher-resolution training targets, preserve calibration and compare progressive 640- and 1,024-pixel schedules. |
| 571–575 | Compare bounded error-driven clone, split and prune policies at increasing density. |
| 576–580 | Begin with first-order directional appearance, score full images, then consider higher orders and memory impact. |
| 581–585 | Address floaters, depth inconsistency, surface orientation and missing background geometry. |
| 586–590 | Compare extended Room and Kitchen fits, selecting density and duration from observed quality gains. |
| 591–595 | Profile high-density 720p projection, sorting, compositing and presentation. Qualify longer representative flights. |
| 596–600 | Integrate selected models and complete private viewer, stability and recovery qualification for Build/0.65. |

Keep the 360p option. Preserve signed private builds and evidence, gate development access on the scene-specific geometry and role receipts, and keep all final views sealed. Use serial guarded GPU work and yield to Triangle Splatting. Keep Phases 451–460 last.



## Phase 550 · Interactive 0.6

Private Splat Apple 0.6 (550) added native free flight, orbit and 255 captured camera poses per scene. The installed viewer presented Room at 29.76 FPS and Kitchen at 29.80 FPS at 1280 × 720 on the test M4, above the 15 FPS target on short paths. Keep 640 × 360 available. Both 350,000-splat models improved the four matched training views. Reflections, close-ups and weakly observed surfaces remain limited. No held-out quality or public release claim. [Evidence and limitations](../../../../../Native/Flight/RESULTS.md) · [Viewer controls](../../../../../Native/Flight/README.md)

## Phase 500 · Private M4 review

The private M4 viewer reproduced both installed renders and all eight recorded previews. The 4,096-point PLY matched the archived export. Room retained 255/255 training cameras, but the development screen missed spatial coverage at 25% and in the stable subset. Two runs reproduced all 765 training frames each. The 6,144-point model recovered exactly. Host checks shifted training spikes. Wide preview p99 varied 11.9%, above the 10% tolerance. QHD exceeded both limits and was never dispatched. No kernel, model, dependency, default or release was promoted. [Warmups](../phase291_320/PHASE494_RESULTS.md) · [Host checks](../phase291_320/PHASE495_RESULTS.md) · [Room support and quality](../phase291_320/PHASE496_497_RESULTS.md) · [Population](../phase291_320/PHASE498_RESULTS.md) · [Renderer tails](../phase291_320/PHASE499_RESULTS.md) · [Private readiness](../phase291_320/PHASE500_RESULTS.md)

## Phase 493 · M4 benchmark review

Phase 491 removed three observer reload warnings and reproduced both Room checkpoints and previews. Phase 492 verified 192 synchronized M4 updates. Kitchen consistently ranked raster backward first. Room’s active-state worker spread was 1.10367× against the 1.10× limit, so its timing remains inconclusive. Phase 493 compared external source designs. No external speed comparison qualified. [491 observer](../phase291_320/PHASE491_RESULTS.md) · [492 measurements](../phase291_320/PHASE492_RESULTS.md) · [493 decision](../phase291_320/PHASE493_RESULTS.md)

Status through Phase 550 · December 14, 2026

## Completed v0.6 campaign · Phases 501–550

One private version for this whole campaign. Preserve Build/0.5 and all qualified workflows. Target 1280 × 720 at 15 FPS on M4, then 640 × 360 at 15 FPS if needed. Measure both scenes under changing camera poses. Separate completed frame times from display presentation and quality. Use verified training assets only, no development or final data. Keep the original training and preview caps intact. New native renderer limits are independent. Use the shared GPU lease, existing admission and resource checks and gaps for Triangle Splatting. No distribution or default promotion.

The team can implement supporting code in parallel. Each phase records its own outcome including any rejection. After 550 reassess quality, held-out eligibility and scaling before expanding hardware coverage. Keep 451–460 last.

- **501** Reproduce the four original previews against training targets
- **502** Audit pose axes, focal lengths, principal points and normalization
- **503** Measure Gaussian footprints and screen coverage
- **504** Compare tile boundary discontinuities to source targets
- **505** Establish visual failure criteria and preserve controls
- **506** Implement an independent continuous Gaussian reference
- **507** Test depth order, transparency and occlusion
- **508** Check projection derivatives numerically
- **509** Check color and opacity gradients numerically
- **510** Decide whether to retain the original training renderer
- **511** Authenticate the complete Room training map
- **512** Authenticate the complete Kitchen training map
- **513** Restore full landmark populations
- **514** Estimate local surface shape and anisotropy
- **515** Fit appearance from training observations
- **516** Check occlusion and filter inconsistent samples
- **517** Test additional density with bounded memory
- **518** Measure Room reconstruction against training targets
- **519** Measure Kitchen reconstruction against training targets
- **520** Select viewer candidates and document remaining gaps
- **521** Define native scene and camera format
- **522** Pin private scene inventory and reject corruption
- **523** Implement resident Metal buffers and runtime shaders
- **524** Implement perspective projection and near-plane guards
- **525** Implement depth ordering and visibility
- **526** Composite continuous ellipses with bounded footprints
- **527** Verify native output against independent reference
- **528** Connect a persistent Metal drawable
- **529** Test resource limits and scene switching
- **530** Validate moving-camera output on both scenes
- **531** Add free-flight translation and speed controls
- **532** Add mouse look, roll protection and field of view
- **533** Add orbit, focus and reset
- **534** Add camera bookmarks and recorded pose shortcuts
- **535** Test navigation, input release and pose recovery
- **536** Freeze paired moving-camera workload
- **537** Measure Room at 1280 × 720
- **538** Measure Kitchen at 1280 × 720
- **539** Evaluate pacing and 640 × 360 fallback
- **540** Decide default resolution from sustained evidence
- **541** Inspect scene detail and coverage at novel poses
- **542** Test scale and opacity refinement
- **543** Evaluate directional appearance and retention criteria
- **544** Compare refinement against the earlier candidate
- **545** Freeze selected private assets and caveats
- **546** Integrate version 0.6 and documentation
- **547** Verify signing, inventory, invalid inputs and recovery
- **548** Exercise installed navigation and scene changes
- **549** Repeat final motion and quality checks
- **550** Publish review and install private Build/0.6

## Prior engineering order after Phase 500 · December 14, 2026

Review flight quality with the owner before assigning a new version. Investigate low-support surfaces, calibrated view-dependent appearance and close-up clipping with held-out evidence. Room development scoring still requires rank 300 support and 15/15 approved poses. Keep 451–460 last, share the GPU between guarded runs and announce each phase. No public release or package promotion.

These windows guide planning. Choose one change at a time from measured evidence. A window can close with a documented rejection or deferral. Research IDs retain their December 11 meaning.

| Phases | Focus | Research IDs | Decision |
| --- | --- | --- | --- |
| **491–493 · reviewed** | Benchmarking and dependency controls | SA-R03, SA-R05, SA-R08 | Observer parity passed. Room timing remains inconclusive. External source review completed without a paired engine speed claim. |
| **494–495** | Native Metal training | SA-R01, SA-R02, SA-R04, SA-R06, SA-R07, SA-R14 | Host check placement shifted the spike. Neither schedule qualified. Isolate host measurement cost under unchanged safety checks before selecting any kernel. |
| **496–497** | Reconstruction quality | SA-R09, SA-R11, SA-R17, SA-R19 | Training coverage is complete. Development geometry failed two breadth checks. Require 15/15 poses and matched multi-seed quality evidence before changing policy. |
| **498–499** | Scale and memory | SA-R12, SA-R13, SA-R16, SA-R18, SA-R20 | Review learned population and memory separately from renderer tails. QHD needs a separate bounded rendering design and independent approval before raising any cap. |
| **500+** | Production readiness | SA-R15 | Keep the private catalog pinned. Assess new model compatibility and distribution requirements separately. Require owner approval for promotion. |
| **451–460 last** | Broader Apple Silicon | SA-R10 | Use a separately authorized host and platform-specific controls. Evaluate M5 acceleration only where available. |

Completed work followed the owner’s order of 476–490 native integration, 461–475 registered reconstruction, then 475A–G Room recovery. Preserve dev414, the Phase 390 renderer, existing checkpoints and held-out roles.

[All 20 technology research decisions](../phase291_320/TECHNOLOGY_RESEARCH_RECONCILIATION_2026-12-14.md)

## [Phase 475G · Room 255/255](../phase291_320/PHASE475E_G_RESULTS.md)

Room reached 255/255 training cameras in two fresh reconstructions from the same exhaustive matches. Independent audits verified 76,919 landmarks and 657,670 observations in each. Training on the first map reproduced step 255 exactly after a cold restart from 239. All 19 checkpoint tensors and 4,096 × 17 exported PLY fields passed. The recovered training preview remains very blurry. Coverage and recovery are verified. Visual quality remains open. No development or final images were read. The 251-view baseline, native viewer catalog, renderer, defaults and release status are unchanged.

Review the prior evidence. [Decisions through Phase 450](../phase291_320/PHASE450_CAMPAIGN_CHECKPOINT.md).

## Phase 405 installed Room

Phase 405 qualified the private opt-in 0.5.0.dev404 subgroup trainer for installed M4 Room continuation from step 117 to 241, five-field PLY and corrected preview. Phase 390 remains the installed compact-loss control. See Phase 406 below. [Evidence and decisions](../phase291_320/PHASE405_INSTALLED_SUBGROUP_TILES_RESULTS.md)


The verified baseline is the opt-in M4 workflow on macOS 26 arm64 and CPython 3.13. The private compact-loss CLI passed the installed Room restart, PLY export and corrected preview on the pinned fixture. Phases 392 and 393 established 6.33% and 6.76% median time-to-quality improvements on two separately frozen Kitchen seeds. [Second seeded result](../phase291_320/PHASE393_KITCHEN_SECOND_SEED_RESULTS.md) Keep compact loss experimental while expanding the evidence. [Installed Room qualification](../phase291_320/PHASE390_INSTALLED_COMPACT_LOSS_RESULTS.md) · [Kitchen development result](../phase291_320/PHASE392_KITCHEN_TIME_TO_QUALITY_RESULTS.md)

| Track | Open blocker | Next qualification gate |
| --- | --- | --- |
| **Room development quality** | **Blocked at 14 of 15 accepted development poses** on the fixed 251-camera map. Phase 396 recovered rank 194. Rank 300 remains short on inlier count and spatial coverage. | The omission and disjoint-source tests failed to add sufficient distributed evidence. Require a new source of support before qualifying any replacement map. Require all 15 poses, an authenticated companion and separately admitted scoring. [Phase 396](../phase291_320/PHASE396_ROOM_RANK194_TRAINING_POSE_POOL_RESULTS.md) |
| **Sustained renderer coverage** | **Bounded installed coverage passed.** Phase 394 verified 264 installed frames over eight cases. Phase 400 added 1,024 exact mixed-scene frames in one process. The installed renderer matched 12,288 frames across three schedules. Physical row simulations passed up to 57,344 rows on one Room camera using repeated 4,096-row fields. Learned training density remains unchanged. [Mixed-scene soak](../phase291_320/PHASE400_RENDERER_SOAK_RESULTS.md) Compaction remains closed under its earlier two-scene gate. | Require separate evidence for larger trained models and repeat the installed workflow on a second Apple Silicon configuration. Preserve exact output and resource checks. [Phase 394](../phase291_320/PHASE394_RENDERER_COVERAGE_RESULTS.md) |
| **Broader Apple Silicon testing** | Native workflow evidence is scoped to the pinned M4 environment. Install, training, checkpoint recovery, export, preview and resource behavior are unqualified on other Apple Silicon configurations. | Freeze a support matrix, starting with one available non-M4 configuration. Record SoC, memory, macOS, Python and dependency versions. Run the same authenticated install, train, cold restart, export and corrected preview checks. Define per-device numerical and performance criteria before execution and publish supported configurations only after those checks pass. [Verified environment](APPLE_SILICON_WORKFLOW_HANDOFF.md) · [Non-M4 gate design](../phase291_320/NON_M4_WORKFLOW_PORTABILITY_PROPOSAL.md) |

## Room recovery

Phase 396 recovered rank 194 with 51 of 186 inliers, 27.42% consensus, 3.6042 px p95 reprojection error and six occupied cells. The camera pool was chosen using a training-camera bracket and the original pose gates were preserved. Rank 300 remains the sole rejection. Its source support concentrates in one corner. The subsequent training-only multiview track audit fell short of the spatial support gate. [Phase 396 result](../phase291_320/PHASE396_ROOM_RANK194_TRAINING_POSE_POOL_RESULTS.md)

1. The Phase 397 one-hop training graph expansion produced 14 off-corner tracks, a gain of 13 where 15 was required. Only one non-dominant cell supported at least five tracks. Close this variant. A future experiment needs a materially different source of distributed training support. [Feasibility result](../phase291_320/PHASE397_ROOM_RANK300_ONE_HOP_FEASIBILITY_RESULTS.md)
2. If the audit supports a separately qualified replacement map, revalidate all 15 development poses under the original numerical thresholds. The current 14 accepted poses remain valid for their original map identity.
3. Once all 15 are independently verified, bind the development companion and freeze the paired Room comparison under the shared GPU lease. Keep all 41 final views sealed. The original 255-registration gate remains incomplete. Renderer qualification can proceed on authenticated training cameras.

## Earlier execution order through Phase 406

1. The second Kitchen gate passed. Retain both common-budget diagnostics when planning a broader development comparison.
2. Preserve passed renderer coverage and Room's 14 accepted poses. Kitchen attribution routes to deterministic tile partials. Phases 401 and 402 passed exactness and full-step timing in both scenes. Sustained Kitchen and installed Room recovery passed. Installed Kitchen passed on the second seed. [Kitchen](../phase291_320/PHASE401_KITCHEN_SUBGROUP_LIVENESS_RESULTS.md) · [Room](../phase291_320/PHASE402_ROOM_SUBGROUP_LIVENESS_RESULTS.md)
3. Reproduce the frozen installed workflow on the first non-M4 configuration and separately expand sustained renderer workload. Publish source identities, acceptance outcomes and resource measurements on the experiment branch. Keep raw artifacts private and preserve the existing single-worker lease and 15% admission ceiling on the shared M4.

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

[Earlier Phase 490 review](../phase291_320/PHASE485_490_RESULTS.md)

## Phase 475 · Registered Room integration

The registered Room workflow rebuilt 251 training images twice, verified poses against the existing sparse map and started from qualified step-121 geometry with fresh optimizer state. Recovery from step 239 reproduced step 241 exactly across 19 tensors, PLY and preview. Original map coverage remains 251/255. No held-out images were read. [Preparation](../phase291_320/PHASE461_467_RESULTS.md) · [Training and display](../phase291_320/PHASE468_475_RESULTS.md)

Review flight quality with the owner before assigning a new version. Investigate low-support surfaces, calibrated view-dependent appearance and close-up clipping with held-out evidence. Room development scoring still requires rank 300 support and 15/15 approved poses. Keep 451–460 last, share the GPU between guarded runs and announce each phase. No public release or package promotion.
