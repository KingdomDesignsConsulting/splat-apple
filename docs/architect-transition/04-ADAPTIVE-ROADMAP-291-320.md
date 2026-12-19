# 04 — Adaptive engineering roadmap through the v0.65 release candidate

## Photorealism first · Phase 611 onward

Improve Room and Kitchen at the captured views and during free flight. Start with matched 720p and 1080p crops on the existing training image references. The most urgent visible defects are block boundaries, gaps, soft glass and furniture edges in Room, and speckling, weak background geometry and unstable highlights in Kitchen. Keep 720p as the image-quality reference while improving 1080p coverage. Retain sustained 1080p at 30 FPS as an application constraint and use 60 FPS and higher resolutions after the visual results justify them.

The first matched tests favored viewport-aware bounds for the next native comparison. A narrow fade softened some boundaries but traded away structural similarity. The residual audit also points to weak depth support as a priority for the next geometry experiments. [Phase 611 results](https://github.com/KingdomDesignsConsulting/splat-apple/blob/94b5507c76f9bf3556cdaf451ad12f17fc4119cc/Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration/phase291_320/PHASE611_RESULTS.md)

1. **Rendering coverage.** Isolate viewport-aware footprint budgeting from smooth elliptical termination. Compare identical scene files, camera paths and work limits. Review edges, coverage, per-view scores and timing before selecting a native candidate.
2. **Geometry.** Diagnose unsupported surfaces and missing background structure with training-only multi-view depth and color agreement. Compare localized refinements in the worst affected regions while preserving the complete Room training map.
3. **Appearance.** Test regularized view-dependent color on the selected geometry, with matched constant-color controls. Prioritize glass and highlights in Room and coherent plastic and metal appearance in Kitchen.
4. **Evaluation.** Inspect paired images and representative close-up flights. Existing matched scores are training diagnostics. Keep Room development evaluation gated on verified spatial support. Keep all final roles sealed. Judge visually apparent gains and regression risk separately for each scene.

Use bounded M4 tests with the existing shared GPU queue. Keep the installed candidates available for comparison. [Phase 601–610 baseline](https://github.com/KingdomDesignsConsulting/splat-apple/blob/f12e69f875c4d5f61bca31c32e91f03d1f42abd8/Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration/phase291_320/PHASE601_610_RESULTS.md)

## Phases 615–617 · Background contribution and color

The visibility audit found that high-error pixels had more background shell contribution and lower coverage in both scenes. A small shell color pilot improved shell-heavy regions, but the broader multi-camera correction fell short of the pre-set thresholds. Keep private v0.66 RC2 and the 720p visual reference. Next isolate weak foreground coverage using calibrated multi-view support and paired renders. Use the Phase 612 viewport-aware planner as the separate 1080p comparison. [Visibility audit](https://github.com/KingdomDesignsConsulting/splat-apple/blob/6ee6c354e9a3e534fc4f3413bd6360c000ffa08a/Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration/phase291_320/PHASE615_RESULTS.md) · [Color pilot](https://github.com/KingdomDesignsConsulting/splat-apple/blob/6ee6c354e9a3e534fc4f3413bd6360c000ffa08a/Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration/phase291_320/PHASE616_RESULTS.md) · [Multi-camera result](https://github.com/KingdomDesignsConsulting/splat-apple/blob/6ee6c354e9a3e534fc4f3413bd6360c000ffa08a/Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration/phase291_320/PHASE617_RESULTS.md)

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

The unchanged training gate passed at 9/12 known poses with every sanity check. The separate 24-frame flythrough localized one sampled pose and rejected 23. The Phase 665 fit improved the paired score for the localized frame. Coverage remains too sparse to assess appearance across the flythrough. [Phase 668 results](https://github.com/KingdomDesignsConsulting/splat-apple/blob/e9dcbff759c888c001dc75bf7290e1210c106c77/Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration/phase291_320/PHASE668_RESULTS.md)

## Phase 667 · Living Room flythrough localization

All-camera reference retrieval improved train-only pose acceptance from 2/12 to 7/12. All seven accepted poses met the sanity checks. The fixed requirement is 8/12, so the separate 24-frame flythrough stays sealed and image quality remains unscored. [Phase 667 evaluation](https://github.com/KingdomDesignsConsulting/splat-apple/blob/743842a77e0d25780f2d4306659fbd9776156d75/Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration/phase291_320/PHASE667_RESULTS.md)

## Phases 661–664 · Living Room camera coverage and source sharpness

Closer-spaced training-video frames improved geometric registration to 250 originals, with 248 meeting the original-only fit support threshold, up from 79. The original-only map was saved privately and earlier assets are preserved. The fixed native sharpness audit found pervasive blur in the original extraction. Fifteen replacement images improve by at least 10% in measured edge width and still grade blurred. Deliver the replacement images in a separate folder and leave appearance fitting pending better source detail. The retest did not clear train-only reference localization checks, so the sealed flythrough was not sampled for new scores. [Photo audit](https://github.com/KingdomDesignsConsulting/splat-apple/blob/d9fd859659fe11b1bc75b718232ca2d87f9cac80/Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration/phase291_320/PHASE663_RESULTS.md) · [Camera map and evaluation gate](https://github.com/KingdomDesignsConsulting/splat-apple/blob/d9fd859659fe11b1bc75b718232ca2d87f9cac80/Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration/phase291_320/PHASE662_664_RESULTS.md)

## Phases 657–660 · Initial private Living Room checkpoint

The 286 training photos produced multiple independent sparse components. The selected 79-camera train-only map supported an initial 42,390-splat PLY. A fixed-calibration alternate did not materially broaden coverage. The user has received the partial model and training-view comparisons privately. The separate 24-frame flythrough remained outside all training steps. Two frozen localization procedures accepted zero test poses, so held-out image quality remains unscored. RC4 is the independently qualified Kitchen opacity preview and does not include this model. [Sparse reconstruction](https://github.com/KingdomDesignsConsulting/splat-apple/blob/a128ce4120e944e61a74203d60f90b7e9ddde1d6/Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration/phase291_320/PHASE657_RESULTS.md) · [Living Room model and flythrough checkpoint](https://github.com/KingdomDesignsConsulting/splat-apple/blob/a128ce4120e944e61a74203d60f90b7e9ddde1d6/Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration/phase291_320/PHASE659_660_RESULTS.md)

## Phase 656 retry · Qualified private RC4 preview

The shared GPU admitted the Kitchen opacity candidate. All four native image checks, the scripted 1080p display trials, and the separate relocated navigation tour passed. Private `0.66-rc4-preview` is installed alongside RC3 and uses the exact sealed 1,511-row Kitchen opacity treatment. Room and calibration are byte-identical. The change improves the measured Kitchen regions with remaining appearance limitations. [Phase 656 result](https://github.com/KingdomDesignsConsulting/splat-apple/blob/1b300577b0cded62b70a7fc37bbb30b4fefc33ff/Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration/phase291_320/PHASE656_RETRY_RESULTS.md)

## Phase 656 · Kitchen opacity native qualification held

The sealed opacity candidate and its matched control passed signing, input checks, and all six CPU preflights. The intact parent reproduced all shared historical native captures. Both candidate guards closed with zero launched workers because the shared GPU stayed above the admission limit. Paired native image scores, paced free flight, and the tour remain pending. Private `0.66-rc3-preview` remains the playable Build. Resume the candidate image test under the shared guard before advancing to the native interaction gates. [Phase 656 evidence](https://github.com/KingdomDesignsConsulting/splat-apple/blob/a2c6c473252703f543bc04d9c647bcf87596f776/Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration/phase291_320/PHASE656_RESULTS.md)

## Phases 651–655 · Qualified private preview and Kitchen opacity

Private `0.66-rc3-preview` is installed side-by-side with RC2. Both scenes exceeded 30 actual presented FPS on both orders of the scripted 1080p pass, and the relocated app passed the integrated 720p navigation tour. The signed internal version remains 0.66 (605). The preview changes renderer allocation and keeps the same models. The Room wall and Kitchen diagonal experiments did not qualify a repair. Layer attribution confirmed rear color on selected Kitchen surfaces. A localized opacity pilot passed across four nearby training views, with 3.39% lower bucket error and 4.22% lower left-table error, and remains staged as private model evidence for native free-flight review. Keep 720p as the fidelity reference. [Preview](https://github.com/KingdomDesignsConsulting/splat-apple/blob/6fb3ae9ecef867f9b427d9b2a2b3b7c8977c1dcf/Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration/phase291_320/PHASE651_RESULTS.md) · [Spot tests](https://github.com/KingdomDesignsConsulting/splat-apple/blob/6fb3ae9ecef867f9b427d9b2a2b3b7c8977c1dcf/Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration/phase291_320/PHASE652_RESULTS.md) · [Allocation](https://github.com/KingdomDesignsConsulting/splat-apple/blob/6fb3ae9ecef867f9b427d9b2a2b3b7c8977c1dcf/Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration/phase291_320/PHASE653_RESULTS.md) · [Layer audit](https://github.com/KingdomDesignsConsulting/splat-apple/blob/6fb3ae9ecef867f9b427d9b2a2b3b7c8977c1dcf/Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration/phase291_320/PHASE654_RESULTS.md) · [Opacity pilot](https://github.com/KingdomDesignsConsulting/splat-apple/blob/6fb3ae9ecef867f9b427d9b2a2b3b7c8977c1dcf/Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration/phase291_320/PHASE655_RESULTS.md)

## Phase 650 · Fidelity and displayed 1080p checkpoint

The foreground-opacity pilot improved most sampled views and fell short of impact gates in both scenes. Keep the qualified scene assets. Viewport-aware 1080p improved all four signed training anchors and 720p captures were exact across packages. Keep 720p as the visual reference. Both signed packages and both scenes exceeded 30 presented FPS on the initial scripted 1080p pass, with a minimum 150-slot window of 34.49 FPS. Sustained GPU contention blocked the reverse-order repeat before any process launched. Keep private v0.66 RC2. Resume the repeat and the relocated app tour under the shared GPU guard, then measure the 60 FPS targets. The 4K and full-resolution priorities still depend on improving visible coverage. [Foreground results](https://github.com/KingdomDesignsConsulting/splat-apple/blob/19a5698294a7a6ffb7ce2d42cdf0bdaa51380a3c/Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration/phase291_320/PHASE618_624_RESULTS.md) · [Visual audit](https://github.com/KingdomDesignsConsulting/splat-apple/blob/19a5698294a7a6ffb7ce2d42cdf0bdaa51380a3c/Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration/phase291_320/PHASE625_632_RESULTS.md) · [Native campaign checkpoint](https://github.com/KingdomDesignsConsulting/splat-apple/blob/19a5698294a7a6ffb7ce2d42cdf0bdaa51380a3c/Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration/phase291_320/PHASE636_650_RESULTS.md)

## Campaign plan · Phases 618–650

Test foreground coverage and calibrate a separate visual audit across camera angles. In parallel, prepare matched native 720p and 1080p qualification. Use measured 1080p presentations to gate any 60 FPS attempt, and use both image quality and displayed performance to gate a new private build. Preserve the current assets, installed versions, and the shared GPU safeguards. [Full campaign and evidence gates](https://github.com/KingdomDesignsConsulting/splat-apple/blob/1232703b5714a47d1f4ebdfbfc59ff506d430510/Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration/phase291_320/PHASE618_650_PLAN.md)

## Phases 612–614 · Rendering coverage and geometry

The viewport-aware planner improved all four matched 1080p images on native M4. The 720p captures still score higher on those views. The depth sweep improved reserved training patch agreement, and the one-splat relocation test lowered rendered scores for both scenes. Keep the current app and use the native planner for the next quality comparison. Check which splats actually contribute to each remaining defect before testing changes to surface coverage and appearance in separate matched experiments. [Native coverage](https://github.com/KingdomDesignsConsulting/splat-apple/blob/714fe943d16315dfc99dd68482523330ec0f40db/Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration/phase291_320/PHASE612_RESULTS.md) · [Depth sweep](https://github.com/KingdomDesignsConsulting/splat-apple/blob/714fe943d16315dfc99dd68482523330ec0f40db/Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration/phase291_320/PHASE613_RESULTS.md) · [Geometry pilot](https://github.com/KingdomDesignsConsulting/splat-apple/blob/714fe943d16315dfc99dd68482523330ec0f40db/Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration/phase291_320/PHASE614_RESULTS.md)

## v0.66 RC2 · 1080p qualification

Private v0.66 RC2 defaults to 1080p for Room and Kitchen. Signed M4 offscreen draws reached 150.90 and 146.51 FPS with byte-identical captures versus RC1. The display stayed locked, so 30 and 60 presented FPS remain pending. Both scenes produced 4K offscreen frames, with significant coverage and quality losses under the current work cap. Keep 4K experimental and 720p available. [Evidence and build status](https://github.com/KingdomDesignsConsulting/splat-apple/blob/f12e69f875c4d5f61bca31c32e91f03d1f42abd8/Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration/phase291_320/PHASE601_610_RESULTS.md).

## Resolution and frame-rate targets after v0.65 RC1

| Output | Target | Evaluation |
|---|---|---|
| 1920 × 1080 | Sustained 30 displayed FPS in Room and Kitchen, then 60 FPS | Repeat longer changing-camera paths on the M4. Measure presentations, missed frames, p95 and p99 intervals, resolved detail and peak memory. Use a 33.33 ms frame budget for 30 FPS and 16.67 ms for 60 FPS. |
| 3840 × 2160 | Full-quality stills first, then measure interactive 4K and work toward sustained 30 FPS | Verify real 4K raster output and compare close-up detail and coverage against the 1080p path. |
| Full resolution | Full native display drawable during interactive use where qualified. Full calibrated source size for reconstruction comparisons. | Report exact pixel dimensions. Preserve the camera field of view or document the crop. Available training inputs in this campaign are 1557 × 1038 for Room and 1558 × 1039 for Kitchen. Larger renders can resolve more of the model, while source texture detail still depends on capture and reconstruction. |

Keep 720p and 360p as selectable fallback modes. For native display resolution use drawable pixels, including the backing scale. Any adaptive resolution mode must report both internal and presented resolution. Keep full-resolution still export available independently of moving-camera rate.

RC1 currently accepts up to 1280 × 720 and retains its 48M projected-area guard. A CPU projection estimate at two training camera anchors per scene gives projected half-extent multipliers of approximately 0.56–0.61 at 720p, 0.43–0.47 at 1080p and 0.25–0.27 at 4K with the unchanged area and 128-pixel footprint caps. These are planning estimates from the current pinned scene models. They do not measure render time or display throughput.

Start with an opt-in 1080p renderer. Improve coverage per unit of work through tighter Gaussian bounds and evaluate explicit level of detail. Profile projection, sorting, compositing and actual presentation before spending GPU time on higher modes. Record resolution, quality and frame timing together on the same paths. Use the existing shared guard and yield between test workers for Triangle Splatting.

The filename is retained for existing links. The [original Phases 291–320 roadmap](https://github.com/KingdomDesignsConsulting/splat-apple/tree/d5ef8f9c1b0023e4e3df745a4bbf3ea439cac169/docs/architect-transition) remains in its immutable transition snapshot. Start with the current disposition in [Technical state](02-TECHNICAL-STATE.md) and use the chronological ledger for actual historical decisions.


## v0.65 · Phases 551–600

The working build is RC1. Close Phase 595 and final Phase 600 with two independent 600-frame motion tests per scene on an unlocked M4 display. See the checkpoint below for offscreen results and local installation.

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

[All 20 technology research decisions](../TECHNOLOGY_RESEARCH_RECONCILIATION_2026-12-14.md)

**v0.65 RC1 checkpoint.** Splat Apple 0.65 RC1 is installed privately and verified at both resolutions offscreen. The selected 640-pixel fits improve the 51-view training comparison, with pooled PSNR gains of 0.726 dB in Room and 1.084 dB in Kitchen over the v0.6 base. Sustained displayed 720p at 30 FPS and final v0.65 signoff remain pending an unlocked display. [Model selection](https://github.com/KingdomDesignsConsulting/splat-apple/blob/707623bf4098f54d0a4ad194d68d15c41260f4a0/Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration/phase291_320/PHASE586_590_RESULTS.md) · [Flight and package results](https://github.com/KingdomDesignsConsulting/splat-apple/blob/707623bf4098f54d0a4ad194d68d15c41260f4a0/Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration/phase291_320/PHASE591_600_RESULTS.md)

**Earlier Phase 565 checkpoint.** Room development eligibility remains blocked by spatial coverage. The wide 720p taper reduced visible seams but lost 0.06–0.26 dB across four training views and increased draw time, so it remains experimental. The bounded Metal learner matched CPU tolerances and passed exact fresh replay and cold restart on M4. Phase 566 starts with higher-resolution training preparation. The sustained displayed 30 FPS target remains a later qualification. [Visual tests](https://github.com/KingdomDesignsConsulting/splat-apple/blob/f57ccab75ac6c544988ecbce631531a8b47ee595/Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration/phase291_320/PHASE556_560_RESULTS.md) · [Training tests](https://github.com/KingdomDesignsConsulting/splat-apple/blob/f57ccab75ac6c544988ecbce631531a8b47ee595/Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration/phase291_320/PHASE561_565_RESULTS.md)

**Phase 550 checkpoint.** Private Splat Apple 0.6 (550) added native free flight, orbit and 255 captured camera poses per scene. The installed viewer presented Room at 29.76 FPS and Kitchen at 29.80 FPS at 1280 × 720 on the test M4, above the 15 FPS target on short paths. Keep 640 × 360 available. Both 350,000-splat models improved the four matched training views. Reflections, close-ups and weakly observed surfaces remain limited. No held-out quality or public release claim. [Evidence and limitations](https://github.com/KingdomDesignsConsulting/splat-apple/blob/4ce3308f537d7d6bc0c8bba499f248a20956c924/Native/Flight/RESULTS.md) · [Viewer controls](https://github.com/KingdomDesignsConsulting/splat-apple/blob/4ce3308f537d7d6bc0c8bba499f248a20956c924/Native/Flight/README.md)

**Earlier Phase 500 checkpoint.** The private M4 viewer reproduced both installed renders and all eight recorded previews. The 4,096-point PLY matched the archived export. Room retained 255/255 training cameras, but the development screen missed spatial coverage at 25% and in the stable subset. Two runs reproduced all 765 training frames each. The 6,144-point model recovered exactly. Host checks shifted training spikes. Wide preview p99 varied 11.9%, above the 10% tolerance. QHD exceeded both limits and was never dispatched. No kernel, model, dependency, default or release was promoted. [Warmups](https://github.com/KingdomDesignsConsulting/splat-apple/blob/4ce3308f537d7d6bc0c8bba499f248a20956c924/Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration/phase291_320/PHASE494_RESULTS.md) · [Host checks](https://github.com/KingdomDesignsConsulting/splat-apple/blob/4ce3308f537d7d6bc0c8bba499f248a20956c924/Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration/phase291_320/PHASE495_RESULTS.md) · [Room support and quality](https://github.com/KingdomDesignsConsulting/splat-apple/blob/4ce3308f537d7d6bc0c8bba499f248a20956c924/Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration/phase291_320/PHASE496_497_RESULTS.md) · [Population](https://github.com/KingdomDesignsConsulting/splat-apple/blob/4ce3308f537d7d6bc0c8bba499f248a20956c924/Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration/phase291_320/PHASE498_RESULTS.md) · [Renderer tails](https://github.com/KingdomDesignsConsulting/splat-apple/blob/4ce3308f537d7d6bc0c8bba499f248a20956c924/Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration/phase291_320/PHASE499_RESULTS.md) · [Private readiness](https://github.com/KingdomDesignsConsulting/splat-apple/blob/4ce3308f537d7d6bc0c8bba499f248a20956c924/Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration/phase291_320/PHASE500_RESULTS.md)

**Earlier Phase 493 checkpoint.** Phase 491 removed three observer reload warnings and reproduced both Room checkpoints and previews. Phase 492 verified 192 synchronized M4 updates. Kitchen consistently ranked raster backward first. Room’s active-state worker spread was 1.10367× against the 1.10× limit, so its timing remains inconclusive. Phase 493 compared external source designs. No external speed comparison qualified. [Observer checks](https://github.com/KingdomDesignsConsulting/splat-apple/blob/4ce3308f537d7d6bc0c8bba499f248a20956c924/Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration/phase291_320/PHASE491_RESULTS.md) · [Benchmark results](https://github.com/KingdomDesignsConsulting/splat-apple/blob/4ce3308f537d7d6bc0c8bba499f248a20956c924/Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration/phase291_320/PHASE492_RESULTS.md) · [External comparison and next test](https://github.com/KingdomDesignsConsulting/splat-apple/blob/4ce3308f537d7d6bc0c8bba499f248a20956c924/Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration/phase291_320/PHASE493_RESULTS.md)

**Earlier Phase 475G checkpoint.** Room reached 255/255 training cameras in two fresh reconstructions from the same exhaustive matches. Independent audits verified 76,919 landmarks and 657,670 observations in each. Training on the first map reproduced step 255 exactly after a cold restart from 239. All 19 checkpoint tensors and 4,096 × 17 exported PLY fields passed. The recovered training preview remains very blurry. Coverage and recovery are verified. Visual quality remains open. No development or final images were read. The 251-view baseline, native viewer catalog, renderer, defaults and release status are unchanged. [Alignment and matching](https://github.com/KingdomDesignsConsulting/splat-apple/blob/4ce3308f537d7d6bc0c8bba499f248a20956c924/Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration/phase291_320/PHASE475A_D_RESULTS.md) · [Geometry, replay and export](https://github.com/KingdomDesignsConsulting/splat-apple/blob/4ce3308f537d7d6bc0c8bba499f248a20956c924/Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration/phase291_320/PHASE475E_G_RESULTS.md)

**Earlier Phase 475 checkpoint.** The private M4 viewer verified eight archived previews. The signed native command also rendered fresh Room and Kitchen controls with exact float, PNG, decoded RGB and AppKit view matches. The registered Room workflow rebuilt 251 training images twice, verified poses against the existing sparse map and started from qualified step-121 geometry with fresh optimizer state. Recovery from step 239 reproduced step 241 exactly across 19 tensors, PLY and preview. Original map coverage remains 251/255. No held-out images were read. [Native qualification](https://github.com/KingdomDesignsConsulting/splat-apple/blob/4ce3308f537d7d6bc0c8bba499f248a20956c924/Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration/phase291_320/PHASE490_CLOSURE_RESULTS.md) · [Preparation](https://github.com/KingdomDesignsConsulting/splat-apple/blob/4ce3308f537d7d6bc0c8bba499f248a20956c924/Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration/phase291_320/PHASE461_467_RESULTS.md) · [Training and export](https://github.com/KingdomDesignsConsulting/splat-apple/blob/4ce3308f537d7d6bc0c8bba499f248a20956c924/Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration/phase291_320/PHASE468_475_RESULTS.md) · [Viewer guide](https://github.com/KingdomDesignsConsulting/splat-apple/blob/4ce3308f537d7d6bc0c8bba499f248a20956c924/Native/SplatApple/README.md)

## Completed checkpoint

Phase 403 passed independent source and worker readback. Phase 404 passed isolated CPU qualification. Phase 405 qualified the private opt-in 0.5.0.dev404 subgroup trainer for installed M4 Room continuation from step 117 to 241, five-field PLY and corrected preview. Phase 390 remains the installed compact-loss control. Phase 406 passed a fresh installed Kitchen run on seed 20403. The opt-in subgroup trainer used its candidate kernel in all 600 backward calls and matched the complete step-600 checkpoint from all six Phase 393 controls. Phases 407–411 identified loss and image VJP as the leading cost and qualified an experimental 11-tap forward filter on four fixed M4 states. Median paired complete-step time fell 20.87% to 30.06% with exact checkpoints. Phases 412–416 qualified the opt-in fixed forward filter on M4. The median paired instrumented training interval fell 19.30% on prepared Kitchen seed 20402. Private 0.5.0.dev414 reproduced Room recovery, export and preview and the complete fresh Kitchen seed 20403 checkpoint. Installed checks establish parity only. Phases 417–450 closed with the private dev414 package unchanged. The two-bank tile change missed its cost target. The new filter gradient passed four fixed-state tests and exact Kitchen and Room recovery. The sustained comparison and both Kitchen time-to-quality comparisons exceeded their timing spread limits. Room remains at 14/15 development poses with all 41 final views sealed. The installed renderer matched 12,288 frames across three schedules. Physical row simulations passed up to 57,344 rows on one Room camera using repeated 4,096-row fields. Learned training density remains unchanged. [Campaign checkpoint](https://github.com/KingdomDesignsConsulting/splat-apple/blob/c1bfd2f48340b74a5ee937b274bed76f15063d5c/Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration/phase291_320/PHASE450_CAMPAIGN_CHECKPOINT.md)

## Other qualification tracks

- **Room development quality.** The [single-omission repair](https://github.com/KingdomDesignsConsulting/splat-apple/blob/c1bfd2f48340b74a5ee937b274bed76f15063d5c/Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration/phase291_320/PHASE431_433_ROOM_GEOMETRY_RESULTS.md) and [independent training witnesses](https://github.com/KingdomDesignsConsulting/splat-apple/blob/c1bfd2f48340b74a5ee937b274bed76f15063d5c/Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration/phase291_320/PHASE434_435_ROOM_HOLDOUT_RESULTS.md) both missed spatial coverage. Preserve all 14 accepted poses on the original map. Require a materially different source of distributed training evidence for rank 300 and revalidate all 15 under the original thresholds before scoring. Keep 41 final views sealed.
- **Renderer scope.** The installed renderer matched 12,288 frames across three schedules. Physical row simulations passed up to 57,344 rows on one Room camera using repeated 4,096-row fields. Learned training density remains unchanged. Preserve the Phase 394 and 400 controls. Verify any new device, actual learned population or expanded raster separately. [Evidence](https://github.com/KingdomDesignsConsulting/splat-apple/blob/c1bfd2f48340b74a5ee937b274bed76f15063d5c/Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration/phase291_320/PHASE450_CAMPAIGN_CHECKPOINT.md)
- **Broader Apple Silicon.** Confirm a genuinely accessible non-M4 Mac, record SoC, memory, OS, Python and dependency inventory, then freeze a platform-specific install/train/restart/PLY/preview gate. The M1 Pro is a possible host if available and authorized. Define numerical and resource scope before execution. [Portability gate](https://github.com/KingdomDesignsConsulting/splat-apple/blob/25c3c43d8bccb4ccae2da9f9670dac46f0b0ed5f/Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration/phase291_320/NON_M4_WORKFLOW_PORTABILITY_PROPOSAL.md)
- **Performance before promotion.** The fixed filter moved Kitchen to raster backward. Room remained loss-led. Retain the two-bank cost rejection and all three timing-spread decisions. Revisit timing variability in a separate counterbalanced study before making new performance claims.

Route numerical failures to correctness first, contention to deferred native work, and harness failures to verified CPU readback or a newly frozen retry when needed. Maintain predeclared costs and gates. Broader production promotion, unbounded scale, deployment and alternative training policies need their own evidence and authority. [Experiment ledger](https://github.com/KingdomDesignsConsulting/splat-apple/blob/4ce3308f537d7d6bc0c8bba499f248a20956c924/Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration/phase321/EXPERIMENT_LEDGER.md)
