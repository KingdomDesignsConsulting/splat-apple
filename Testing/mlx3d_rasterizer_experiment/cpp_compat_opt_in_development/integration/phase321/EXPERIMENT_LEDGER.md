# Successor recovery campaign

The Phase 320 engineering report at 2c63608643ed9f75f60a7521a5cf8bf2b1936b2b retains the Phase 260 SH0 trainer and the Phase 295 filename-order control. The Phase 299 Metal pilot verified the direct shape derivative for the two original failing rows. Phase 318 found a separate five-step violation on the selected baseline.

| Assignment | Owner | Scope |
|---|---|---|
| P321 implementation | Kernel specialist | Opt-in full-population direct shape derivative with fixed-order reductions and bounded workspace |
| P321 recovery | Qualification specialist | Run original Phase 287, Phase 296 and Phase 318 recovery fixtures under the unchanged M4 supervisor |
| P321 verification | Independent reviewer | Compare gradients with a separate reference and audit numerical, resource and integration coverage |
| Integration | Lead architect | Coordinate the serial GPU queue, record dispositions and publish each experiment to GitHub |

Recovery is the first gate. Retain the original camera schedule, checkpoint identities and acceptance tolerances. Report resource use and complete-step timings after numerical qualification. The Phase 317 held-out set is already scored against the selected baseline. Future reconstruction comparisons require a separately frozen evaluation cohort.

## Phase 321 CPU evidence and physical disposition

The full-population candidate is experimental and opt-in. It uses an unchanged RGB forward path, fixed-order per-tile sums and per-Gaussian reductions for 17 float32 partials. The two-million-interaction cap implies 129.70 MiB for those partials before factors, sorting and other workspace. The projected shape derivative falls back to the selected graph at the determinant clamp.

Authenticated all 57 tensors across the three saved original checkpoints and the corresponding training-view identities. Five synthetic scenes passed an independent whole-render finite-difference check of the CPU oracle. Complete CPU float32 geometry and contraction on the retained original pixels passed 28 of 28 comparisons against the 64-digit reference. Largest error was 6.175e-10, or 1.55% of the applicable bound. The separate whitening model also passed all 28 comparisons. See [the independent audit](../phase291_320/PHASE321_INDEPENDENT_CPU_AUDIT.md) and [the factor precision receipt](../phase291_320/phase321_factor_precision.json).

The guarded host launch produced no supervisor receipt. The shell sandbox denied process enumeration, and the host execution request expired. The developer toolchain also lacked an offline Metal compiler. Zero new GPU workers, admissions, numerical recovery results or resource measurements were recorded. The [frozen four-worker experiment](../phase291_320/PHASE321_INTEGRATED_RECOVERY.md) remains pending. Camera-order comparisons depend on measured recovery and are deferred.

Follow-up CPU checks exercised 2 million interactions across 100,000 Gaussians, including key decode and gather bounds. A separate fixture verified order-sensitive segmented sums for 17 components. An offline installation of a temporary experimental wheel resolved the module byte-for-byte. Metal import and execution remain outside those checks. [Readiness evidence](../phase291_320/phase321_readiness_audit.json)

## Phase 322 depth-key overflow

The numerical reviewer found a forward-path defect while checking the tile ordering inherited by Phase 321. When a float32 normalized depth rounds to one, the computed depth field reaches 2³². Packing it can move an even tile's interaction key into the next tile and can make an odd tile's far interaction sort as depth zero. The independent CPU counterexample verified incorrect tile membership and an RGB and color gradient difference. Both saved original failure captures reproduced the frozen ID lists and had zero modeled spills. The defect has its own qualification path.

The derived opt-in planner saturates the integer depth before packing. Five CPU regressions passed, including ordinary key parity, stable ties, an invisible depth extremum and the interaction cap. The [guarded M4 probe](../phase291_320/PHASE322_TILE_KEY_CONTRACT.md) is frozen for signed VJPs, RGB and exact list segmentation. Its physical execution is pending. [Independent audit](../phase291_320/PHASE322_DEPTH_PACKING_AUDIT.md)

## Handoff

Resume Phase 321 and 322 as distinct serial M4 jobs. The Phase 321 matrix covers the independent numerical fixture, both original one-step failures and the selected baseline's five-step failure. The Phase 322 diagnostic covers affected and unaffected tiles. The recovery and forward contracts have independent acceptance gates. Use fresh output names and preserve all original artifacts. Both executable contracts and CPU reproduction commands are linked above.

## Physical M4 results

The first two workers stopped at RGB comparison because each harness treated the one-output list from MLX VJP as a tensor. The retry unpacked the single array without changing the kernels, fixtures or thresholds. Both original report and log digests are retained. [Initial attempts](../phase291_320/phase321_322_initial_m4_attempts.json)

**Phase 321 passed.** Five signed-upstream cases passed all five gradient fields, exact forward RGB and repeated gradient byte comparisons. The candidate passed all four pairs for each preserved Phase 287, 296 and 318 fixture with zero measured parameter, state and gradient difference. The selected baseline passed one of four pairs per fixture. The candidate's median first-step time ratios were 0.9514, 0.9787 and 1.0023 respectively. These are checkpoint-local measurements. A training-generated checkpoint and coverage through a population edit are the next gate. [Physical readback](../phase291_320/phase321_physical_readback.json)

**Phase 322 passed.** The isolated depth-key correction passed all four synthetic tile-list, projected RGB and signed-gradient cases, plus the empty and cap conditions. The two preserved original captures had zero saturations and exact tile-list and RGB parity. This qualifies the separate planner diagnostic on the measured fixtures. [Physical readback](../phase291_320/phase322_physical_readback.json)

Both phases used the frozen M4 supervisor and zero reused workers. Phase 321 completed four fresh workers and Phase 322 completed one. The earlier two harness failures are counted separately.

[Physical results, scope and reproduction](../phase291_320/PHASE321_322_M4_RESULTS.md)

## Phase 323 sustained recovery through population editing

Ran all three original filename-order Bonsai seeds from step 600 with the selected trainer and the Phase 321 candidate. Both arms used the frozen tile planner and original population policy. Each arm trained to 719, saved its own checkpoint, then compared the live and restored sessions over the scheduled step-720 edit and through step 725. The independent audits verified 47 source hashes, all three worker and admission chains, and the 12 private checkpoint files and edit lineage. All six arms passed edit-integrity checks, including survivor moments and zero child moments.

| Seed | Candidate recovery | Control first tolerance violation | Candidate median step time change | Development PSNR change |
|---|---|---:|---:|---:|
| 20402 | Exact through 725 | 722 | +12.17% | +0.005121 dB |
| 20403 | Exact through 725 | 721 | +4.27% | +0.002395 dB |
| 20404 | Exact through 725 | 725 | +5.62% | +0.000017 dB |

The candidate produced bitwise-identical RGB and zero state deltas on all six continuation steps for every seed. The frozen control produced bitwise-identical RGB only on its first continuation step for each seed. Sustained median timings use 114 steps per arm after warm-up, with explicit timing exclusions in the contract. Peak sampled live plus cache was 410,196,455 bytes for the candidate and 168,847,083 for the control. Minimum sampled free memory was 61% and maximum admitted GPU utilization was 30%. Three fresh workers and zero reused workers completed.

Select the Phase 321 derivative as the opt-in recovery candidate for the next matched camera-order study. Its six-step recovery evidence includes one real scheduled edit at the measured Bonsai size. The short development continuation establishes no meaningful reconstruction improvement. A fresh paired training comparison should use identical planner settings, track equal-time quality alongside recovery, and reserve a separately frozen final cohort. Keep the Phase 322 planner on its own qualification track until it has world-parameter and continuation evidence.

[Phase 323 contract and reproduction](../phase291_320/PHASE323_POPULATION_RESUME_CONTRACT.md) · [Physical readback](../phase291_320/phase323_physical_readback.json) · [Independent checkpoint and lineage audit](../phase291_320/phase323_independent_resume_readback.json)

## Phase 324 camera-order decision

All six new M4 workers passed checkpoint continuation with zero measured state difference. Both arms used the Phase 321 derivative, frozen tile planner and identical initial data within each seed. The constrained shuffle passed all four original Phase 296 development thresholds.

| Seed | Step-600 PSNR change | Step-600 SSIM change | Equal-time PSNR change | Shuffle elapsed change |
|---|---:|---:|---:|---:|
| 20402 | +1.842 dB | +0.07131 | +0.899 dB | −3.61% |
| 20403 | −0.109 dB | +0.02456 | +0.531 dB | −7.65% |
| 20404 | +0.447 dB | +0.03726 | +0.327 dB | −2.45% |

The independent audit verified 53 source hashes, six complete admission and worker chains, and all 114 stored tensors. The median endpoint gain was 0.447 dB and the median common-time gain was 0.531 dB. All three shuffled arms reached 14 dB at or before step 180 and attained 16 dB at least once. No filename-order arm reached 16 dB. GPU admission peaked at 33%, sampled free memory bottomed at 60%, and sampled live plus cache peaked at 1,338.09 MiB. All six workers were fresh.

**Decision:** select constrained shuffle with the Phase 321 derivative for independent scene qualification. Seed 20403's lower endpoint warns against selecting the schedule on any single stopping step. Phase 323 bounds the derivative's recovery benefit and its additional sustained cost. Phase 324 isolates schedule cost within the derivative, so it cannot establish the combined pipeline's speed against Phase 260. The next matched study should include the Phase 260 filename-order control, the Phase 321 filename-order control and the Phase 321 constrained shuffle on the same independently frozen scene. Make common-time held-out quality and recovery the joint decision criteria. Reserve the previously scored Bonsai final set as a baseline record.

[Phase 324 frozen protocol](../phase291_320/PHASE324_CANDIDATE_CAMERA_ORDER_CONTRACT.md) · [Independent hardware readback](../phase291_320/phase324_independent_schedule_readback.json)

## Phase 325 independent-scene cohort freeze

Selected Mip-NeRF 360 Room because it supplies an independent scene with 311 registered images and a PINHOLE image variant. Partitioned the metadata into 255 training, 15 development and 41 final views. The evaluator independently reproduced all three disjoint lists, image IDs, hash ranks and input metadata digests. This freeze opened zero pixel files and consumed no map points.

The subsequent reconstruction must stage and calibrate from training images alone. Localize development and final poses against the fixed training map. Keep COLMAP's corner convention for pose fitting. When converting to the integer-center raster, resize the two intrinsic axes independently and subtract half a pixel from each resized principal point once. The supplied undistorted variant inherits upstream rectification. The frozen manifest defines the evaluation as within-acquisition interpolation on a scene separate from Bonsai.

[Room cohort and required isolation](../phase291_320/phase325_room_metadata_split.json) · [Split reproduction](../phase291_320/freeze_phase325_room_split.py)

## Phase 326 Room mapping attempt and retry

The training-only build staged 255 frozen roles, extracted 1,272,470 feature rows, and matched 1,785 candidate pairs. The largest model registered 251 cameras with 44,676 points. The four missing training views were a contiguous tail of the sequence. A second model registered those views and shared 20 cameras with the primary model. Matching links in the initial database provided only 0–2 unique 2D-to-3D correspondences per missing view against the primary model. The 255-camera gate remained in force and no development images were opened.

A separate raw checksum guard found a changed SQLite hash after mapping. Two SQLite header counters accounted for the complete difference. The reviewers recovered the exact pre-mapping digest in memory and kept the original database unmodified. Geometry still failed the coverage gate. The wider-overlap retry reuses authenticated features and prior pair rows, adds train-only pair edges, and maps from scratch using a disposable copy of the frozen matcher database.

[Independent first-map readback](../phase291_320/phase326_first_map_independent_readback.json) · [Overlap-24 retry contract](../phase291_320/PHASE326_ROOM_OVERLAP24_REPAIR.md)

The overlap-24 retry stopped in matching because it generated zero new pair rows. A direct check of the pinned PyCOLMAP pair generator found identical 1,785-pair sets for both settings, with gaps of 1 through 128 in powers of two. The failure receipt has SHA-256 ae3a2e5ed6e15f2556444b9c5313c0afe0d1e0fe8c514254490cd95d5c1c32f1 and the retained run log has SHA-256 5d8d7a6d9e04eff51f5ce838e8d0e4e9445d9ba6b7e103a28362c81377f91571. This was a pair-selection failure before remapping. The next repair uses the 20 shared training views to align the two original submodels, initializes only the four missing poses and rebuilds tracks from the original verified training database.

The submap recovery stopped before pose transfer. PyCOLMAP returned no train-to-train similarity at the preregistered reprojection gate of at least 50% support within 4 pixels. There was no retriangulation, bundle adjustment or held-out access. This rejection is separate from the quadratic overlap harness outcome. Keep both originals and their logs. [Alignment failure readback](../phase291_320/phase326_submap_alignment_independent_failure.json)

The targeted CPU probe matched 120 pairs within 16 authenticated training images and considered only the 31 preregistered new edges. Ten contained verified geometry with 1,249 inliers in total. The four missing cameras had 3, 0, 0 and 0 distinct primary-map landmark correspondences from those edges, below the gate of 50 each. Independent readback reproduced the counts and exact source bytes. No PnP, new mapping or image reads followed this result. [Targeted pair readback](../phase291_320/phase326_targeted_pair_readback.json)

**Decision:** stop the Room track at 251 of 255 registered views. Phase 327 remains frozen and unrun. Room development and final pixels remain sealed. Move independent-scene qualification to Kitchen, which has 279 registered metadata entries and permits the same 255-view training schedule while reserving 12 development and 12 final views.

## Phase 328 Kitchen cohort freeze

Frozen 279 registered Kitchen views from metadata. Selected 255 training, 12 development and 12 final views across 12 filename strata. The same 255-view schedule is available for the controlled comparison. A separate binary parser and selection implementation reproduced every filename and role. The freeze consumed no images or map points. The shared metadata helper reproduces the existing Room manifest byte-for-byte.

[Kitchen manifest and restrictions](../phase291_320/phase328_kitchen_metadata_split.json) · [Reproduction](../phase291_320/PHASE328_KITCHEN_METADATA_FREEZE.md)

## Phase 329 Kitchen training-only reconstruction

The preregistered quadratic plus linear graph used 2,784 pairs among the 255 training views. The second pass preserved every original row and added 999 local pairs, including 899 verified geometries. A single fitted PINHOLE model registered 255 of 255 training cameras, with 181,092 points and 1,167,817 observations. All tracks have more than one camera. Mean reprojection error was 0.331 px and the 95th percentile point error was 0.988 px. The CPU builder took 427.6 seconds.

An independent binary parser and SQLite audit verified the entire training role set, observation backlinks, five sparse file digests, and exact pair graph. The map builder read no development or final image pixels. The training database was retained unchanged while a separate copy served the mapper. [Physical readback](../phase291_320/phase329_kitchen_map_readback.json) · [Frozen reconstruction](../phase291_320/PHASE329_KITCHEN_TRAIN_MAP_CONTRACT.md)

## Phase 330 Kitchen development localization

All 12 development poses passed independent fixed-map localization. The worst per-view p95 reprojection error was 2.196 px and the median per-view p95 was 1.620 px. The weakest view still retained 1,773 inliers at an inlier fraction above 68%. Map bytes, database bytes and fitted training calibration were authenticated before and after. The 12 final views remained sealed. [Independent pose readback](../phase291_320/phase330_kitchen_development_readback.json)

## Phase 331 Kitchen three-arm decision

All nine guarded M4 workers completed and all 15 predeclared gates passed. All nine workers passed the live-to-restore continuation tolerances, and all six derivative workers had zero measured continuation state differences. The independent audit checked 50 pinned source files and 171 stored tensors. Peak admitted GPU utilization was 23%, minimum sampled free system memory was 55%, and peak sampled live plus cache was 3,515.44 MiB.

| Treatment minus control | Median endpoint PSNR | Median equal-time PSNR | Median elapsed ratio |
|---|---:|---:|---:|
| Deterministic filename vs original filename | +0.150 dB | +0.268 dB | 1.009 |
| Deterministic shuffle vs deterministic filename | +4.261 dB | +4.068 dB | 0.982 |
| Deterministic shuffle vs original filename | +4.429 dB | +4.499 dB | 1.010 |

Each shuffled arm first observed 16 dB at step 240, in 4.86–4.93 s. None of the six filename-order arms reached 16 dB by step 600. The schedule contrast on the same derivative isolates the larger development-quality effect. The combined contrast measures the user-facing prototype against the original at a common observation budget. These are 256 × 192 development scores on Kitchen.

**Decision:** nominate the Phase 321 derivative plus Phase 324 constrained shuffle for Kitchen's sealed final-view qualification. Both the nomination and the original control are locked before any of the 12 final images are opened. Final localization must use the fixed Phase 329 map. Compare the original and combined checkpoints selected by the next frozen protocol without updating the map, calibration or model parameters. Archive the derivative-filename arm for attribution. The experimental branch is the only qualified scope so far.

[Results and reproduction](../phase291_320/PHASE331_M4_RESULTS.md) · [Independent readback](../phase291_320/phase331_kitchen_three_arm_readback.json)

## Phase 332 time-matched Kitchen checkpoints

Six fresh fixed-fixture runs produced all 60 planned training checkpoints. The readback verified 1,140 tensors and six live-to-restore checks. Combined arm step-600 states reproduced the original Phase 331 state bytes for all three seeds. Original atomic control endpoint development drift was +0.420, +0.323 and +0.241 dB. The frozen budgets selected original/combined steps 600/540, 600/600 and 600/600. The median time-matched development gain was +4.092 dB.

The median full elapsed ratio was **1.08215**, over the fixed 1.05 ceiling. Phase 332 failed the performance gate. The shared-GPU supervisor used a 15% admission ceiling, with 9% peak admitted utilization and 51% minimum sampled free system memory. The prior Phase 331 speed pass was a separate run. These measurements do not isolate the cause of the timing difference. Retained archive bytes support the blinded quality test under unchanged final acceptance criteria. [Archive results and audit](../phase291_320/PHASE332_KITCHEN_ARCHIVE_REPLAY_RESULTS.md)

## Phase 333 sealed final pose localization

The replay and endpoint checkpoint identities, exact timing cutoffs and unchanged 5% hard elapsed cap were frozen before the first final image access. The pre-access protocol permits diagnostic held-out scoring after an elapsed-only failure. It preserves the failed gate in the final qualification decision. All 12 final views localized against the fixed Phase 329 training map, with no development access or rendering. Worst per-view p95 reprojection error was 2.300 px against the 4 px limit. The weakest view had 1,532 inliers. The independent audit read back the immutable map, role, pose and scoring-selection evidence. [Final pose readback](../phase291_320/phase333_kitchen_final_localization_readback.json)

## Phase 334 sealed Kitchen result and short-term decision

All 12 fixed final views were scored once for the frozen original and combined checkpoints in each seed and each budget cohort. The independent audit replayed all 144 labeled metric records from three durable worker ledgers. Median gain was +3.371816 dB at step 600 and +3.369381 dB at the fixed earlier run's timing budgets. Minimum paired SSIM gains were +0.064075 and +0.064336 respectively. All four quality gates passed. The replay elapsed ratio remained 1.082147 against a 1.05 ceiling, so final qualification failed. Peak admitted GPU utilization was 7% under the 15% shared-hardware gate, minimum sampled free system memory was 58%, and maximum tracked active plus cache was 286.73 MiB.

**Decision:** retain the combined trainer as an experimental quality and recovery candidate. The original continues to be the selected control. The sealed Kitchen cohort now documents a held-out interpolation result and cannot serve as a fresh selection gate. Do not repeat the short-term trials to chase timing variance. Start the reliable Apple Silicon engineering track with a checkpoint-to-preview workflow based on the existing validated v2 checkpoint and bounded Metal forward path. Later integration work can measure full training/export/render on peak memory, observable failures, and deployment-scale recoverability.

[Independent final readback](../phase291_320/phase334_kitchen_final_readback.json) · [Frozen selection and evaluation contract](../phase291_320/PHASE334_KITCHEN_FINAL_EVALUATION_CONTRACT.md)

## Phase 335 Apple Silicon trainer and renderer engineering starts

The first opt-in workflow authenticates a versioned prepared-camera descriptor and a version 2 SH0 checkpoint, validates the bounded data-only codec, renders one Metal frame, and publishes an exclusive PNG and completion receipt. CPU-only validation can verify the artifacts before Metal initializes. The preview rejects depth values that would overflow the packed key used by the frozen planner. The existing trainer invocation and codec are preserved. This begins the checkpoint and render boundary needed for a reliable prepared-training and resume workflow.

Eleven CPU regression cases passed. The first M4 supervisor invocation stopped before GPU admission because the checkout's package was missing from Python's search path. Its private failure report has SHA-256 d4e6d4b57110191bdfb3f6f084d9497e742ba3d61292451ae8aa7121c61156f9. The fixed harness sets the checkout root before parent preflight. Two fresh guarded physical workers then passed on the retained original and derivative-shuffle step-600 Kitchen checkpoints. Both produced exact float32 frames and identical decoded 256 × 192 PNG pixels against the frozen forward renderer. The preview read no image pixels. Peak admitted GPU utilization was 6%, below the 15% shared-hardware ceiling.

[User-facing command and descriptor](../../../../../README.md#previewing-an-sh0-checkpoint-on-apple-silicon) · [Physical smoke contract](../phase291_320/PHASE335_CHECKPOINT_PREVIEW_SMOKE_CONTRACT.md) · [Independent readback](../phase291_320/phase335_checkpoint_preview_readback.json)

## Phase 336 prepared training, resume and preview

Introduced the opt-in `mlx_gs.prepared_train` command. It verifies a byte-pinned descriptor and bounded training-only input bundle, ties the v2 checkpoint identity to that descriptor, and saves an authenticated checkpoint and preview descriptor after successful validation. The completion receipt is published last. A CPU-only mode checks inputs and resume compatibility without loading Metal. The original trainer path is maintained.

All 18 independent CPU regression cases passed, including corrupt input, invalid lineage and resume identity, atomic publication and interrupted completion. The M4 comparison used 255 prepared Kitchen training targets and a shared 15% admission ceiling. Uninterrupted 121-step training and 119 steps followed by a checkpoint reload and two additional steps yielded identical v2 bytes and all 19 decoded tensors. The scheduled step-120 edit cloned 58, split 70 and pruned 128, and retained 4,096 live Gaussians. The existing preview command produced identical raw float32 RGB and decoded 256 × 192 PNG pixels for the two endpoints. No development or final images were accessed.

Measured entry-point wall times were 4.036 s uninterrupted, 2.253 s for the 119-step leg, and 0.091 s for the resume leg. The separate preview calls took 0.019 and 0.013 s. These calls shared a worker process and a compilation cache; the first training invocation may include cold compilation. Peak sampled allocator live plus cache was 1,639,112,912 bytes, with 58% minimum free system memory and 10% peak admitted GPU utilization. This result qualifies one seed and one population edit. A fresh-process test will separately exercise the ordinary module CLI across a process restart.

[Public workflow](../../../../../README.md#prepared-sh0-training-and-resume-on-apple-silicon) · [Frozen M4 contract](../phase291_320/PHASE336_PREPARED_TRAINING_CONTRACT.md) · [Independent readback](../phase291_320/phase336_prepared_training_readback.json)

## Phase 337 fresh-process CLI restart

The pinned Kitchen fixture completed in four separately admitted Python processes using ordinary module commands. One trained uninterrupted to step 121, one stopped at step 119, a third resumed through steps 120 and 121, and a fourth rendered the resumed checkpoint. The audit authenticated the worker chain and independently verified identical Phase 336 and 337 step-119 and step-121 checkpoint bytes and all 19 tensors, the step-120 edit, the float32 RGB frame, and the decoded PNG and PNG file hash. The run opened no raw dataset images.

| Fresh CLI process | Wall time | Maximum process RSS |
|---|---:|---:|
| Uninterrupted to step 121 | 4.521 s | 199.33 MiB |
| Initial 119 steps | 2.632 s | 197.20 MiB |
| Resume for two updates | 0.296 s | 180.80 MiB |
| Preview PNG and receipt | 0.236 s | 61.86 MiB |

Wall times include interpreter startup and CLI I/O. RSS is separate from the sampled MLX live plus cache in Phase 336. This one-seed run measures workflow cost and does not establish performance superiority. Peak admitted utilization was 11%, and the supervisor deferred the resume while measurements were 25% and 18%. The 15% ceiling applied to every launch.

**Decision:** the opt-in train, checkpoint, resume and render milestone is verified for the measured 256 × 192, 4,096-start SH0 fixture and one scheduled population edit on the M4. Capacity, projected overlap, longer recovery and install-from-package qualification remain separately scoped before a default promotion.

[Frozen process contract](../phase291_320/PHASE337_PREPARED_PROCESS_RESTART_CONTRACT.md) · [Independent readback](../phase291_320/phase337_prepared_process_restart_readback.json)

## Phase 338 higher-resolution preparation and restart through two edits

The 336 × 252 Kitchen bundle preserved the full 4:3 raster, all 255 training views, the sampler, and each initial parameter and extrinsic byte. It increased pixel count by 72.27% and serialized to 65,029,934 bytes under the v1 64 MiB cap. The independent audit verified its pixel-center transform and preflighted all 255 initial depth ranges. The prepared fixture and CLI run excluded development and final targets.

Four guarded fresh CLI processes passed. Uninterrupted 241 steps exactly reproduced the 239-step checkpoint plus two-step resume at the final v2 bytes and all 19 tensors. Edits matched at step 120 (58 clone, 70 split, 128 prune) and 240 (45 clone, 83 split, 128 prune), with 4,096 endpoint Gaussians. The independently decoded preview matched the exact float32 RGB hash and 336 × 252 PNG. Peak process RSS was 316,981,248 bytes and peak admitted GPU was 12%. Wall times were 8.946 s uninterrupted, 6.974 s prefix, 0.353 s resume and 0.244 s preview. The training-camera preview diagnostic was 16.182 dB at 248,522 tile interactions. These timings and quality measurements are for the measured fixture.

[Phase 338 contract](../phase291_320/PHASE338_PREPARED_RESOLUTION_CAPACITY_CONTRACT.md) · [Independent M4 readback](../phase291_320/phase338_prepared_capacity_readback.json)

## Phase 340 saturated-key checkpoint preview

Added the explicit version-2 preview renderer using the separately proven saturated depth-key planner. Version-1 descriptors still use the previous plan and reject unsupported packed depth. On the guarded M4, both versions produced identical float32 RGB and decoded PNG on the no-spill control. The spill witness was rejected by version 1 before publication. The version-2 preview retained both expected tile anchors and agreed with the independent ordered float64 oracle within 6.38e-8. A CPU auditor reopened and verified the receipts and PNG bytes. Peak admitted GPU was 10%. These results apply to the preview path. [Contract](../phase291_320/PHASE340_CORRECTED_PREVIEW_CONTRACT.md) · [Independent result](../phase291_320/phase340_corrected_preview_readback.json)

## Phase 339 offline-installed Apple Silicon workflow

A standalone opt-in wheel built from the pinned Phase 337 source twice to the same SHA-256. An offline scratch installation verified the wheel record, all 21 installed modules and pinned dependencies from an unrelated empty directory. CPU validation, negative digest checks and all 29 source-identical regression tests passed.

Four separate installed-wheel M4 command processes then repeated uninterrupted training, the step-119 checkpoint, resume across the step-120 edit, and preview. Reopened files matched the earlier source-checkout checkpoint bytes, all 19 tensors, float32 RGB and the decoded PNG. Maximum admitted GPU was 12% and peak process RSS was 208,748,544 bytes. No development or final inputs were read. The wheel stays local. [Wheel and CPU contract](../phase291_320/PHASE339_INSTALLED_WORKFLOW_CONTRACT.md) · [Independent M4 readback](../phase291_320/phase339_installed_m4_readback.json)

## Phases 341–342 authenticated streaming and 640 × 480 restart

The new opt-in streamed trainer separates camera and initialization arrays from a digested ordered target table and fixed 16-view raw RGB8 shards. It retains each actual frame's authenticated bytes through normalization. Validation checks every view, and training reauthenticates each consumed view. The existing dense format retains its 64 MiB cap and distinct checkpoint identity. Eight new streaming CPU cases passed alongside the 18 prepared-training cases.

The exact 640 × 480 Kitchen fixture preserves its 255 training roles, full field of view, sampler, and 4,096 initial rows. It carries 235,008,000 target bytes in 16 shards. CPU preflight independently authenticated all frames and estimated a maximum of 1,314,805 initial interactions with one-pixel padding, under 2 million. The forecast is for initial states.

Four fresh guarded M4 CLI processes passed. The continuous 121 updates and the separate 119+2 run reproduced the scheduled edit (53 clones, 75 splits, 128 prunes), exact checkpoint and all 19 tensors, and exact float32 RGB and linked PNG. Uninterrupted loop time was 12.459 s, or 9.71 updates/s. End-to-end process times were 13.231 s, 10.926 s, 0.450 s and 0.263 s. Peak process RSS was 201,572,352 bytes and peak admitted GPU was 8%. The measured preview used 861,009 tile interactions. The one training-camera score was 15.187 dB. No raw dataset, development or final images were opened by the M4 run.

[Streamed input contract](../phase291_320/PHASE341_STREAMED_TRAINING_CONTRACT.md) · [Frozen benchmark](../phase291_320/PHASE342_STREAMED_TRAINING_BENCHMARK_CONTRACT.md) · [Independent M4 readback](../phase291_320/phase342_streamed_benchmark_readback.json)

## Phase 343 corrected tile-key training core

Three guarded 32 × 16 synthetic M4 scenes exercised exact ordinary-order parity, an even-tile spill and an odd-tile wrap. Both affected cases recovered the independently enumerated order, with maximum corrected RGB and signed-gradient errors of 1.09e−7 and 5.04e−7. The retained arrays cover all five world-gradient fields. Two live and reloaded branches reproduced the step-120 split from two to four Gaussians and the step-121 continuation. At both steps all 19 tensors and the full checkpoint bytes matched. The backend identity rejected the bare legacy checkpoint identity. Both GPU admission readings were 0% under the shared 15% ceiling. This qualifies the internal trainer on the stated fixtures in one process.

[Result and reproduction](../phase291_320/PHASE343_KEYFIX_TRAINING_RESULTS.md) · [Independent native readback](../phase291_320/phase343_keyfix_training_independent_readback.json)

## Phase 344 installed streamed training and corrected preview

Two builds of the private 0.2.0.dev344 wheel agreed byte for byte. A fresh offline environment passed 40 CPU tests and authenticated all 255 prepared targets. Two serialized M4 processes then reproduced the Phase 342 streamed checkpoint across the scheduled edit and the Phase 340 spill preview, including exact checkpoint bytes, all 19 tensors, and the independent float32 and PNG comparisons. The launch guard preserved an incomplete first attempt and admitted the fresh retry only after the competing process exited. Peak admitted GPU utilization was 7%. Loaded source hashes verify the isolated installed CLI origins. The wheel remains private.

[Installed qualification](../phase291_320/PHASE344_INSTALLED_V2_RESULTS.md) · [Independent readback](../phase291_320/phase344_installed_v2_independent_readback.json)

## Phases 346–347 separate resolution and population extensions

The CPU sweep evaluated 16 initial 4:3 sizes and screened candidate fixtures before native testing. Phase 346 kept 4,096 initial Gaussians, scaled the full frame to 704 × 528 and streamed all 255 authenticated targets. Phase 347 kept the earlier 336 × 252 targets and appended 2,048 visible training-map landmarks for 6,144 initial Gaussians. The padded initial interaction estimates were 1,572,419 and 603,253. The original two-million runtime limit applied to both.

Each of the two four-process campaigns reproduced the uninterrupted checkpoint, all 19 tensors, and preview bytes. The higher-resolution run crossed edits at 120 and 240 and achieved 8.758 updates/s with 228.11 MiB maximum process RSS. The higher-population run crossed edit 120 at 22.085 updates/s with 296.11 MiB maximum process RSS. Peak GPU admission was 7% for both. The fixtures give separate evidence for these two dimensions of capacity.

[Fixture and sweep design](../phase291_320/KITCHEN_NEXT_CAPACITY_FIXTURES.md) · [Native results](../phase291_320/PHASE346_347_CAPACITY_EXTENSIONS_RESULTS.md)

## Phase 345 corrected streamed training across cold processes

A version-3 streamed descriptor opts into the saturated depth-key trainer and its corrected preview. The checkpoint identity carries both the backend and the exact descriptor digest. Eight fresh M4 processes reproduced both the uninterrupted and restarted endpoint for each fixture. On Kitchen at 640 × 480, the resume crossed edit 120. Every decoded tensor, optimizer and sampler field and the preview also matched the Phase 342 ordinary-backend reference. For the synthetic spill, the independently decoded corrected PNG matched the float64 depth-order oracle on every channel. The reconstructed legacy spill differed on 204 channels. Peak GPU admission was 7%. The campaign used training-only inputs.

[Process results](../phase291_320/PHASE345_PROCESS_RESULTS.md) · [Independent corrected readback](../phase291_320/phase345_independent_process_readback.json) · [Independent capacity readbacks](../phase291_320/phase346_independent_process_readback.json) and [Phase 347](../phase291_320/phase347_independent_process_readback.json)

## Phase 349 same-state throughput diagnostic stops at numerical parity

The locked same-state comparison stopped before a valid timing matrix. Both routes rendered identical RGB and loss at the failing comparison. Two Gaussian row-4056 gradient components exceeded the frozen tolerance, with maximum absolute difference 1.6088132e−5. The report isolates the likely camera from the resource sequence and records a highly ill-conditioned near-plane projection. The precise gradient path still requires a named native capture. The optimization selection criterion was not evaluated, and the earlier elapsed gate is unchanged.

[Failure evidence and follow-up](../phase291_320/PHASE349_KITCHEN_TIMING_DIAGNOSIS_RESULTS.md)

## Phases 350 and 357 portable authored streamed inputs

The CPU packer converts an authenticated ordered training manifest and normalized camera geometry into the existing streamed store. It supports raw RGB8 and already-oriented same-size RGB PNG/JPEG, authenticates each bounded regular input from its open descriptor, and validates the result before receipt-last publication. Thirteen CPU tests covered both backend profiles, a streamed bundle above 64 MiB, unsafe members and paths, and a publication failure.

A fresh ordinary packer invocation reassembled the 640 × 480 Kitchen store from its authenticated frames. All 255 targets, all 16 shards, the target index, geometry and corrected descriptor matched exactly. The ordinary streamed validation command then authenticated the complete store and the existing corrected step-119 checkpoint. The crossover measured input interoperability on CPU.

[Source authoring contract](../phase291_320/PHASE350_STREAMED_BUNDLE_AUTHORING.md) · [Full-scene crossover](../phase291_320/PHASE357_STREAMED_INGESTION_RESULTS.md)

## Phase 354 authenticated checkpoint-to-PLY export

The optional CPU exporter validates the original checkpoint and descriptor, writes the existing 17-field little-endian PLY layout, and commits a receipt for a new output directory. Independent parsing preserved every bit of the five parameter arrays for the 4,096-row corrected Kitchen checkpoint and a synthetic 100,000-row codec-limit checkpoint. Median fresh-process export times were 59.0 ms and 87.3 ms, respectively. Six CPU regression tests passed, including wire format, the row limit and publication failures. This qualifies parameter interchange.

[Export contract](../phase291_320/PHASE354_CHECKPOINT_PLY_EXPORT.md) · [Independent byte readback](../phase291_320/phase354_export_ply_readback.json)

## Phase 348 process-death recovery at training publication

The CPU fault controller killed six owned child processes at named publication boundaries. The guarded M4 campaign then interrupted real corrected training just before and after the step-120 completion marker. The pre-marker directory had authenticated model and preview files, with no completion marker. The post-marker result passed CPU validation of all 255 views and the actual checkpoint. A fresh step-121 recovery matched the uninterrupted Phase 345 checkpoint, all 19 tensors, the preview descriptor and frame hash. The process-death experiment preserved the original and incomplete outputs and used the shared GPU guard.

[Fault experiment and evidence](../phase291_320/PHASE348_PUBLICATION_FAULT_RESULTS.md)

## Phase 352 offline-installed corrected training and preview

The private 0.3.0.dev352 wheel reproduced byte for byte from the selected GitHub source. A fresh environment passed 46 CPU tests, including incompatible target and mixed-backend restore rejection. Two admitted M4 processes authenticated the installed import paths and reproduced the corrected step-121 checkpoint, all 19 tensors, the preview descriptor and the exact spill PNG and decoded pixels. The wheel qualifies this M4, macOS 26 arm64 and CPython 3.13 configuration.

[Offline corrected results](../phase291_320/PHASE352_INSTALLED_CORRECTED_RESULTS.md) · [Native readback](../phase291_320/phase352_installed_m4_readback.json)

## Phase 356 preview receipt ordering and reported write failure

The CPU fault matrix found that preview could report a directory-sync failure with a visible success marker. Preview now syncs the PNG directory and parent before installing the completion marker and withdraws the marker if its final directory sync reports failure. The isolated candidate passed 15 CPU tests and eight actual subprocess cases. Successful PNG bytes, decoded pixels and the receipt matched the baseline. The observed process-death behavior on either side of the marker stayed consistent.

[Baseline fault evidence](../phase291_320/PHASE356_PREVIEW_PUBLICATION_FAULT_FINDINGS.md) · [Fix qualification](../phase291_320/PHASE356_PREVIEW_PUBLICATION_FIX_RESULTS.md)

## Phase 353 full-budget corrected restart

The frozen 640 × 480 fixture completed 600 uninterrupted updates and a separate continuation from the authenticated step-121 checkpoint through 239, 255, 510 and 600. All 600 sampled view indices, both sampler wraps, the five nonempty edit events, lineage, optimizer, RNG, all 19 tensors and the final bytes matched. The public preview bound to the exact endpoint frame and decoded PNG. A CPU attempt to resume step 600 for one more update was rejected without publishing output. The uninterrupted loop took 52.696 s and the six fresh processes peaked at 228,327,424 bytes RSS. The shared guard preserved the first incomplete admission attempt and admitted the fresh retry after the interfering process exited.

[Full-budget results](../phase291_320/PHASE353_FULL_BUDGET_RESTART_RESULTS.md) · [Readback](../phase291_320/phase353_full_budget_readback.json)

## Phase 351 exact renderer interaction limit

Two isolated M4 preview commands used analytic 6,061-Gaussian fixtures differing by 20 tile interactions. At 2,000,000 interactions, the corrected renderer produced the expected RGB code on every decoded pixel. At 2,000,020 it emitted the expected capacity error and exit 1, with empty stdout and no output. Independent inspection verified the actual output and the lease. The two-million limit remains fixed.

[Exact-boundary results](../phase291_320/PHASE351_PREVIEW_CAPACITY_BOUNDARY_RESULTS.md) · [Native readback](../phase291_320/phase351_preview_capacity_m4_readback.json)

## Phase 358 independent Room workflow reliability

Prepared the 251 registered Room training views at 384 × 256 from the previously authenticated fixed map. The portable packer made a version-3 store with 74,022,912 target bytes in 16 shards. Independent CPU readback authenticated every frame and the normalized camera geometry. Four guarded M4 CLI processes reproduced the step-120 edit (57 clones, 71 splits, 128 prunes), the exact step-121 checkpoint and all 19 tensors. External corrected preview matched the training frame and decoded PNG. Peak process RSS was 118,063,104 bytes. The prior 255-view Room quality gate remains incomplete and development and final images stayed sealed.

[Room workflow result](../phase291_320/PHASE358_PORTABLE_ROOM_RESULTS.md) · [Independent output readback](../phase291_320/phase358_independent_room_m4_readback.json)

## Phase 361 exclusivity under simultaneous training publication

Two actual CLI-entry processes staged valid but distinct corrected checkpoints before either reserved the shared fresh path. One reserved the directory, and the other received the expected exclusive-creation failure while it was empty. The winner then published exact control model, preview descriptor and completion receipt bytes. A late same-path invocation preserved them. The other checkpoint published successfully to a fresh path. The test exercised real filesystem publication with synthetic numeric stubs on CPU.

[Contention procedure and result](../phase291_320/PHASE361_TRAINING_PUBLICATION_CONTENTION.md)

## Phase 355 conditioned world-position derivative witness

The guarded capture identified the Phase 349 mismatch as world-position y and z at the same near-plane Gaussian and camera. The deterministic values reproduced the earlier exception exactly. The atomic values shifted inside tolerance in this capture. Both projected gradients passed the independent float64 raster comparison on the captured native inputs, while the signed world-position pullback exceeded tolerance for both native routes. The float32 projected covariance condition was about 86,725 and the determinant floor was inactive. Lifting the same projected cotangents through a float64 projection differential substantially reduced the error and route spread. This points to the conditioned projection derivative and preserves the original failed gate.

[Witness and oracle readback](../phase291_320/PHASE355_CONDITIONED_VJP_RESULTS.md)

## Phase 359 consolidated offline installed workflow

Two exact-source builds of the private 27-module wheel agreed byte for byte. An isolated offline install passed 66 CPU tests and reproduced complete 255-view Kitchen preparation and the corrected two-view spill store. Four fresh admitted CLI processes used the installed packer's synthetic output for training, prefix, resume and preview. The split path matched the direct run on exact checkpoint bytes, all 19 tensors, the preview descriptor and decoded PNG. The installed CPU exporter ran after GPU lease release and preserved all five parameter fields for every row of the same endpoint PLY. All eight admission readings were 0%.

[Consolidated results](../phase291_320/PHASE359_CONSOLIDATED_WORKFLOW_RESULTS.md) · [Readback](../phase291_320/phase359_installed_workflow_readback.json)

## Phase 362 reduced mean pullback CPU diagnosis

The isolated float32 emulator replaces the conditioned mean pullback after the existing projected reduction. Independent float64 derivatives from the same cotangent agreed with all four stage-local cases. The deterministic signed full fixed-native-forward comparison still exceeded tolerance by about 8.5%. The separate fully float64 projection changed the underlying forward reference. Serial and balanced CPU summation controls showed that accumulated projected precision can materially affect the signed result. The full product gate remains open.

[Reduced pullback contract](../phase291_320/PHASE362_REDUCED_MEAN_PULLBACK_CONTRACT.md) · [Independent transport and reduction controls](../phase291_320/PHASE362_MEAN_TRANSPORT_DIAGNOSTIC.md)

## Phase 365 decomposition of the remaining signed world-mean error

The CPU replay held the Phase 355 native forward inputs and signed image cotangent fixed. With modeled float32 pixel arithmetic, a grouped projected sum gave a 0.789 tolerance ratio and per-pixel directional mean contraction gave 0.485. A float64 sum of the same modeled projected terms gave 0.347. These comparisons identify sensitivity to both term arithmetic and accumulation. The exact native SIMD, fused arithmetic and transfer behavior remains a separate physical test. The captured deterministic projected result still misses under the fixed reference.

[Signed residual results](../phase291_320/PHASE365_SIGNED_PRODUCT_DECOMPOSITION_RESULTS.md)

## Phase 363 isolated native reduced mean pullback

One guarded M4 worker replayed the retained projected cotangents through the standalone stable mean kernel. Both fixed-native-forward signed comparisons met tolerance (0.884× atomic and 0.940× deterministic). All stage-local comparisons passed and all 4,095 unselected rows retained identical bytes for each capture. The ordinary, conditioned and determinant-floor controls confirmed eligibility and bypass. The fully float64 world-projected products remained outside tolerance. The original Phase 349 result remains a failed comparison. This is a result on one retained witness.

[Native results](../phase291_320/PHASE363_NATIVE_REDUCED_MEAN_VJP_RESULTS.md) · [Readback](../phase291_320/phase363_native_mean_vjp_readback.json)

## Phase 366 capped footprint and actual raster support

The authenticated Phase 355 witness lies outside the full image under the 1,000-pixel capped radius box. The current clamped planner assigns it to edge tile 191. A fixed-list CPU replay verified its contribution in all 256 pixels. Removing just that row changed 630 decoded channels with a maximum float RGB difference of 0.01838146. Six synthetic controls distinguished overlap from alpha support. Strict capped-box rejection constitutes a separate forward policy and requires paired rendering and reconstruction evidence. The current numerical qualification keeps the existing footprint policy.

[Footprint support evidence](../phase291_320/PHASE366_FOOTPRINT_SUPPORT.md)

## Phase 364 scene-scale conditioning census

CPU geometry and fixed-rule compositor replay examined the pinned Kitchen and Room training cameras at their measured endpoints without opening target pixels. The Phase 362 gate selected 32 camera-row pairs on 25 Kitchen cameras and 160 pairs on 60 Room cameras. None of the nominal capped boxes overlaps the raster. The existing tile and alpha rules still yielded accepted contributions for 30 Kitchen and 113 Room pairs. The census nominates one reproducible witness per scene from the accepted-pixel ranking and records exact checkpoint, camera, role and prepared-target identities for subsequent native measurement.

[Conditioning census and selection](../phase291_320/PHASE364_CONDITIONING_CENSUS.md)

## Phase 367 native per-pixel directional pullback

The isolated M4 diagnostic used the same retained tile, native alpha inputs and signed cotangent as the earlier near-plane witness. Directional accumulation before projected reduction met the fixed-native-forward tolerance at 0.050× for the loss cotangent and 0.334× for the signed cotangent. Reduced native signed ratios were 0.884× and 0.940×. Unselected rows and bypass controls retained exact bytes. Independent CPU readback reproduced the native lane totals. Fully float64 forward products still exceeded tolerance. Two independent real-scene witnesses supply the next decision evidence.

[Native directional results](../phase291_320/PHASE367_NATIVE_DIRECTIONAL_MEAN_VJP_RESULTS.md) · [Integration acceptance](../phase291_320/PHASE369_EXPERIMENTAL_CONDITIONED_BACKEND_GATES.md)

## Phase 368 independent conditioned-scene decision

Both formulations processed the same authenticated projections and cotangents on the two preselected scene witnesses. Directional mean contraction passed all four fixed-native-forward comparisons. Its signed ratios were 0.405× in Kitchen and 0.000137× in Room. The reduced method passed Room and missed Kitchen signed (2.887× at the transport stage and 8.601× against the full fixed-forward reference). The Room directional case covered 16 ordered tiles and all 4,096 witness pixels. Independent analytic CPU transport agreed with the frozen finite differences. The fully float64 Kitchen signed product remains outside tolerance. The shared admission samples were 0% in both workers.

The result meets the directional-only gate for an isolated experimental trainer implementation. The selected backend and prior gate decisions are preserved.

[Real-scene results](../phase291_320/PHASE368_REAL_SCENE_MEAN_VJP_RESULTS.md) · [Experimental integration gates](../phase291_320/PHASE369_EXPERIMENTAL_CONDITIONED_BACKEND_GATES.md)

## Phase 370 conservative alpha feasibility

An independent cropped-tile quadratic bound proposed excluding only interactions with a modeled alpha margin below the shader cutoff. Exhaustive CPU emulation checked every proposed pixel visit from the two pinned cameras. The tighter bound retained the active offscreen witness tiles and proposed 57.16% of raw Kitchen interactions and 29.42% in Room. A sampled reachable-work estimate was 60.48% in Kitchen and 4.90% in Room. These are model counts before filter cost.

[Alpha feasibility evidence](../phase291_320/PHASE370_CONSERVATIVE_ALPHA_FEASIBILITY.md)

## Phase 372 native alpha omission on the archived lists

One admitted M4 worker evaluated the existing Metal alpha helper on all 102,693,376 in-bounds pixel visits in the nominated interactions. Every value was below cutoff. All 4,352 positive witness visits reached cutoff on retained interactions. Survivors kept their original order and both complete native float32 frames matched the original bytes. The original cap accounting and depth normalization remained fixed. The nominations were precomputed, so this verifies the archived forward paths and leaves net filter cost unmeasured.

[Native omission evidence](../phase291_320/PHASE372_NATIVE_ALPHA_OMISSION_RESULTS.md)

## Phase 369 experimental version-4 directional trainer

The new descriptor selects a separate backend and checkpoint identity while using the same streamed storage and corrected preview. A bounded tile replay preserves the native order. In the M4 activation probe the selected position row used the exact directional gradient and persisted a fresh Adam update. All other gradients, forward RGB and loss matched the independently initialized v3 control. The ordinary camera had zero selected rows and matched all five gradients exactly.

Four subsequent literal CLI processes reproduced the alternating training sequence and step-120 edit (78 clones, 50 splits, 128 prunes). The uninterrupted and restarted step-121 model bytes, all 19 arrays, optimizer and RNG state, and public corrected preview matched. Peak literal process RSS was 178,814,976 bytes. All ten samples admitted at 0% under the 15% shared guard. Incompatible v3/v4 restore was rejected.

[Directional backend](../phase291_320/PHASE369_DIRECTIONAL_BACKEND_CONTRACT.md) · [Native restart result](../phase291_320/PHASE369_DIRECTIONAL_RESTART_RESULTS.md) · [Independent readback](../phase291_320/phase369_directional_restart_readback.json)

## Phase 375 integrated directional gradient across independent scenes

Actual v3 and v4 backward calls used the retained Kitchen and Room projections and cotangents. Both forward frames, all four other parameter gradients, and every unselected position gradient matched exactly. All six selected row and cotangent comparisons met the frozen fixed-native-forward tolerance. Kitchen signed measured 0.405×, and both Room rows were below 0.000138×, including the 16-tile worklist. The separate fully float64 world-projected Kitchen comparison still fell outside tolerance.

[Integrated robustness result](../phase291_320/PHASE375_INTEGRATED_DIRECTIONAL_VJP_RESULTS.md) · [Independent readback](../phase291_320/phase375_integrated_directional_vjp_readback.json)

## Phase 371 installed experimental directional workflow

Two exact-source builds of the 30-module wheel agreed byte for byte. An offline isolated install passed 67 CPU tests, validated the four retained backend forms, rejected all six mixed v4 restore directions, and checked preview/export identity and the exact 4,096-row PLY. Three serialized M4 CLI processes reproduced the installed active first update, the step-119 to step-121 restart through the real population edit, and the corrected preview. Independent readback verified the loaded module hashes, every checkpoint tensor, the source and restored checkpoint bytes, the selected parameter and Adam moment, and the decoded PNG. All six GPU admission readings were 0%.

[Installed directional result](../phase291_320/PHASE371_INSTALLED_DIRECTIONAL_RESULTS.md) · [Readback](../phase291_320/phase371_installed_directional_readback.json)

## Phase 373 compaction cost and exact forward

The float32 diagnostic proposed only slots inside the native-verified omission set. Every compact list preserved the protected witnesses and original survivor order, with byte-identical full native RGB. Six paired candidate/baseline measurements included eligibility, compaction, allocations, synchronization and render. The median paired ratio was 0.861× on Kitchen and 1.695× on Room, so the frozen two-scene cost gate failed. The original cap remained charged.

[Compaction timing and exactness](../phase291_320/PHASE373_COMPACTION_COST_RESULTS.md)

## Phase 374 matched native directional-step cost

Seven matched warm pairs per camera started from independently fresh identical states outside the stopwatch. The ordinary v4/v3 median paired ratio was 1.00471×. In the active case it was 1.05217× with one selected row and 310 tile visits. Paired forwards, loss and unaffected gradient bytes matched. The time covers a synchronized update on each measured camera and preserves the separate Phase 332 elapsed and Phase 349 numerical decisions.

[Matched timing results](../phase291_320/PHASE374_DIRECTIONAL_THROUGHPUT_RESULTS.md)

## Phase 376 full-budget directional recovery

Seven admitted M4 processes qualified the experimental v4 backend on the authenticated 255-view, 640 × 480 Kitchen stream. The observed reference and five cold literal training segments matched all 600 sampler exposures, both wraps, and all five nonempty edit events. The step-600 model bytes, 19 tensors, optimizer, RNG, lineage and corrected preview matched exactly. The genuine step-601 request refused publication at the authenticated limit.

The observed 600-update run used the directional worklist on 19 updates across 18 camera slots, from step 4 through step 597. The largest worklist selected two rows and charged 864 tile visits. All 14 launch samples admitted at 0% against the shared 15% ceiling.

[Full-budget directional results](../phase291_320/PHASE376_DIRECTIONAL_FULL_BUDGET_RESULTS.md) · [Readback](../phase291_320/phase376_directional_full_budget_readback.json)

## Phase 378 native directional replay budget refusal

An authenticated one-step experimental v4 CLI used a synthetic single tile with 1,415 selected interactions. The original list fit the raster limit, and the directional replay charged 2,002,225 visits. The native process returned exit 1 with the exact two-million-visit error, empty stdout and no output directory. Independent readback verified the fixture and control arithmetic and the shared lease. The below-ceiling 1,414-row control was checked on CPU.

[Replay budget refusal and readback](../phase291_320/PHASE378_DIRECTIONAL_VISIT_BOUNDARY_RESULTS.md)

## Phase 377 worklist cost and staged directional mechanism

Both native paths produced identical worklists, row ordering, offsets and directional gradients on the two frozen scenes. In seven matched pairs per scene, the device worklist plan cost 1.419× the existing host plan in Kitchen and 5.497× in Room. The separately synchronized ordinary projection VJP was the largest measured isolated component, at 2.693 ms and 1.701 ms. Those component timings describe the fenced diagnostic and cannot be summed into a full-step time. Keep the existing host worklist and focus further investigation on reusing the projection graph.

[Mechanism measurements](../phase291_320/PHASE377_DIRECTIONAL_MECHANISM_RESULTS.md)

## Phase 379 certified compact-list backward equivalence

With fixed captured inputs, the actual v4 forward and VJP ran on the original and certified ordered survivor lists in Kitchen and Room. Both loss and signed cotangents matched exact RGB and all five native gradient fields in each scene. Independent reopening verified all 24 field comparisons, selected masks and direct position arrays. This establishes exact omission behavior for the tested snapshots, alongside the separate failed Phase 373 cost gate.

[Compact-list derivative result](../phase291_320/PHASE379_COMPACT_DIRECTIONAL_VJP_RESULTS.md)

## Phases 380–381 independent Room recovery and shared projection

Fresh Room v4 training consumed the authenticated 251-view store with a new parameter initialization and identity. The first update activated two rows across 32 directional interactions. Observed uninterrupted training and the cold 239+2 chain matched at step 241 across both nonempty edits, all 19 tensors, full checkpoint bytes and the corrected preview. The observed reference counted 52 active updates.

The isolated projection-reuse diagnostic passed exact native comparison of RGB and all five gradients in six cases. Paired synchronized VJP ratios were 0.9810 and 0.9814 on Kitchen and 0.9327 and 0.9045 on Room. These measure the derivative diagnostic.

[Room results](../phase291_320/PHASE380_DIRECTIONAL_ROOM_RESTART_RESULTS.md) · [Projection reuse](../phase291_320/PHASE381_PROJECTION_FORK_RESULTS.md) · [Workflow handoff](APPLE_SILICON_WORKFLOW_HANDOFF.md)

## Phase 382 exact optimizer updates

Independent CPU readback reopened the native Kitchen outputs and four checkpoints. The isolated projection fork matched v4 on both actual Adam updates, including one directional-active and one ordinary view. Loss, RGB, all five gradients, 19 decoded tensors and complete checkpoint bytes matched at both steps. The auditor tied all 49 source-manifest files to the verified GitHub checkpoint. Advance to cold recovery and paired complete-step cost with the fork still experimental.

[Optimizer results and evidence hashes](../phase291_320/PHASE382_FORK_OPTIMIZER_RESULTS.md)

## Phase 383 cold recovery and full-step timing contract

The source freeze adds a four-process Room recovery comparison against v4 and the Phase 380 endpoint. The cold suffix exercises an active directional step, ordinary steps and the second population edit. After exact recovery, the guarded matrix measures twelve synchronized update pairs per active and ordinary camera on Kitchen and Room. The predeclared median fork/v4 limits are 0.98 for active and 1.02 for ordinary, separately in each scene. CPU preflight authenticated both fixtures and all six job definitions. The contract was frozen before native execution.

[Qualification contract and commands](../phase291_320/PHASE383_PROJECTION_QUALIFICATION_CONTRACT.md)

**Native disposition.** Six fresh workers passed cold Room recovery and exact timed update parity. The fork matched v4 and the retained Phase 380 endpoint at step 241, including exact outputs over the active and ordinary resumed suffix. Median paired fork/v4 ratios were 0.98706 active and 1.00121 ordinary on Kitchen, and 0.97896 active and 0.99202 ordinary on Room. Kitchen active missed its 0.98 limit. Keep projection reuse experimental and profile the complete Kitchen v4 step before selecting another optimization.

[Native qualification and independent readback](../phase291_320/PHASE383_PROJECTION_QUALIFICATION_RESULTS.md)

## Phase 384 two-scene v4 training profile

Twelve synchronized complete updates and five separate diagnostics per case passed exact Phase 383 output and checkpoint checks. Loss plus image VJP ranked highest on both Kitchen and both Room states. Sampled image cotangents matched the training step. The conditional Room profile ran after the installed smoke passed. Prioritize an exact loss/image-VJP candidate, then apply a matched full-step cost gate. [Native and independent readback](../phase291_320/PHASE384_385_OVERNIGHT_RESULTS.md)

## Phase 385 installed Room restart, export and preview

The pinned v4 installation recovered steps 238–241 from the authenticated Phase 383 fork prefix, including directional activation at 238 and the edit at 240. Full checkpoint bytes and 19 tensors matched v4. CPU PLY export preserved all five parameter fields, and corrected preview reproduced the retained float and decoded RGB and PNG bytes. Two individually admitted installed native workers verified explicit cache-cap coverage. The overnight queue is closed. [Qualification and decision](../phase291_320/PHASE384_385_OVERNIGHT_RESULTS.md)

## Phase 386 exact loss attribution and immutable filter reuse

The original five-moment loss and all four candidate training states matched exactly, including image cotangents, all gradients and full Adam checkpoints. The median paired complete-step ratio missed 0.98 in every case (Kitchen 0.996801 / 0.993631, Room 0.996434 / 1.011222). Keep frozen v4. The independently fenced convolution forwards and input VJPs outweighed filter construction on both scenes. Focus the next experiment there. [Results and decision](../phase291_320/PHASE386_LOSS_WORK_RESULTS.md)

## Phase 387 three-lane convolution input VJP

The candidate preserves the five-lane forward loss and reduces the convolution input VJP to the three RGB-dependent moments. All four states passed exact intermediate adjoints, loss, RGB cotangent, gradients, optimizer and full checkpoint bytes. Median paired complete-step savings were 6.68–8.21% against the existing v4. Advance to sustained and cold training checks, with the candidate experimental. [Native evidence and decision](../phase291_320/PHASE387_THREE_LANE_LOSS_RESULTS.md)

## Phase 388 sustained and cold Room qualification

The Phase 387 three-lane loss candidate passed 241 uninterrupted steps and an independent 124-step cold suffix starting at 117. Both real edits, complete exposure and worklist traces, all 19 tensors, whole endpoint checkpoint bytes and corrected preview agreed with the verified v4 control. The initial attempt admitted no workers, while the retry admitted three independently. Progress to a longer paired and installed experimental integration gate. [Exact evidence and scope](../phase291_320/PHASE388_COMPACT_LOSS_RESTART_RESULTS.md)

## Phase 389 sustained paired compact-loss training

Eight cold CLI launches completed 3,364 updates with exact checkpoints and camera/edit/worklist traces. Both scenes passed the predeclared exactness, jitter and 0.98 elapsed ratio gates. Median paired training ratios were 0.949374 Kitchen and 0.922547 Room. Room's two pairs were close to the preset spread ceiling. Advance to an isolated candidate-installed Room workflow. [Results and scope](../phase291_320/PHASE389_PAIRED_LOSS_TRAINING_RESULTS.md)

## Phase 390 installed compact-loss CLI

The reproducible private wheel adds the exact Phase 387 loss and a distinct opt-in entry. Installed Room steps 118–241 matched the native candidate's sampled signatures, the genuine v4 checkpoint in all 19 fields and whole bytes, the corrected PNG and the five PLY parameter fields. Two workers completed under the shared admission policy. Scope is the isolated installed M4 workflow. [Results and qualification](../phase291_320/PHASE390_INSTALLED_COMPACT_LOSS_RESULTS.md)

## Phases 391 and 391B Room development pose qualification

The primary localization accepted 12 of 15 frozen development views. The preregistered CPU fallback accepted rank 236 and brought the independently verified count to 13 of 15. Ranks 194 and 300 still fail inlier ratio and spatial coverage, respectively. Wider search added landmarks without passing those checks. Keep time-to-quality blocked. Test distinct matching mechanisms on the two rejected views before readmitting scoring. The Phase 392 assembler authenticated the training fixture and rejected the incomplete receipt before any development pixel reads or output creation. All 41 final views stayed sealed. [Primary results](../phase291_320/PHASE391_ROOM_251_DEV_LOCALIZATION_RESULTS.md) · [Fallback results and decision](../phase291_320/PHASE391B_ROOM_DEV_FALLBACK_RESULTS.md)

## Phase 391C targeted Room matching and Phase 392 Kitchen preflight

All four frozen targeted methods on the two remaining Room rejections failed. Rank 194 reached 25.27% consensus with 47 inliers, short of 50. Rank 300 reached two inlier cells at best, short of four. Room remains at 13 of 15 with all 41 final roles sealed. The separate CPU Kitchen preflight verified the 12 existing development camera poses and 640×480 calibration against the frozen v4 training fixture. Prepare the next development-only comparison on Kitchen. [Room results and decision](../phase291_320/PHASE391C_ROOM_DEV_TARGETED_MATCHING_RESULTS.md) · [Kitchen preflight](../phase291_320/PHASE392_KITCHEN_DEV_METADATA_PREFLIGHT.md)

## Phase 392 Kitchen time-to-quality preparation and first native attempt

The distinct 12-view Kitchen development companion passed CPU assembly and full target readback at 640×480. The frozen training and scoring workers use separate native admission. Native training attempt 1 stopped after three exact, fresh 600-step workers when worker 4 could not meet the existing 15% admission gate. Thirty checkpoints and 570 tensor fields passed independent readback. The scorer requires a fresh and complete exact six-worker report. [Companion](../phase291_320/PHASE392_KITCHEN_DEV_COMPANION_RESULTS.md) · [Attempt 1](../phase291_320/PHASE392_KITCHEN_TIME_TO_QUALITY_ATTEMPT_1.md)

## Phase 392 Kitchen compact-loss time-to-quality decision

The fresh retry completed six cold workers, 3,600 updates and 60 exact positive-step checkpoints. All routes first cleared the development target at step 240. Median paired compact/v4 time was 0.936678 and all spread gates passed. The common-budget sample selected compact step 600 and v4 step 540, with compact −0.150812 dB and −0.012332 SSIM on the shared trajectory. Keep the candidate opt-in and repeat on a second frozen Kitchen initialization before broader claims. [Results and decision](../phase291_320/PHASE392_KITCHEN_TIME_TO_QUALITY_RESULTS.md)

## Phase 396 Room development recovery

Rank 194 passed the unchanged pose gate using a frozen training-only viewpoint pool, with 51 of 186 inliers and six occupied cells. Preserve 14 accepted poses, the original map, and the rank-300 rejection. Train-only diagnostics support a bounded multiview track feasibility audit for rank 300. Room time-to-quality remains blocked and all 41 final views stayed sealed. [Result and next action](../phase291_320/PHASE396_ROOM_RANK194_TRAINING_POSE_POOL_RESULTS.md)

## Phase 397 Room rank-300 support feasibility

A frozen one-hop expansion increased off-cell training tracks from 1 to 14, short of a net gain of 15. Only one non-dominant cell met the five-track minimum, short of three. Close the variant. Preserve all 14 accepted Room development poses, the frozen map, and the 41 sealed final views. [Results](../phase291_320/PHASE397_ROOM_RANK300_ONE_HOP_FEASIBILITY_RESULTS.md)

## Phase 393 second Kitchen seed qualification

Seed 20403 passed after a scoped archive-reader fix and fresh retry. All 60 checkpoints were exact. Compact loss reached step-240 development quality 6.76% sooner by median paired time. Its latest common-budget observation was −0.194231 dB and −0.003855 SSIM below v4's earlier snapshot on the shared trajectory. [Result](../phase291_320/PHASE393_KITCHEN_SECOND_SEED_RESULTS.md)

## Phase 394 sustained installed renderer

Four fresh leased workers passed source/installed parity and historical anchors across eight camera/raster cases and 264 installed frames. Peak count was 1,628,067 interactions. The existing renderer passes bounded repeated preview on these two M4 fixtures. [Result](../phase291_320/PHASE394_RENDERER_COVERAGE_RESULTS.md)

## Phase 395 direct RGB moment pullback

All four exactness checks passed and all four paired full-step timings missed the 0.98 gate against compact loss. Retain the Phase 387 route and refresh attribution before selecting another optimization. [Result](../phase291_320/PHASE395_DIRECT_RGB_PULLBACK_RESULTS.md)

## Phases 398 and 399 compact-loss and backward attribution

Exact profiles route ordinary Kitchen to raster backward and Room to loss. Kitchen active was effectively tied. The Kitchen split isolated tile partials at 26.377 and 29.962 ms, ahead of sort and row reduction, with exact checkpoints. Measure subgroup liveness before timing a fixed-order dead-group reduction candidate. [Current profile](../phase291_320/PHASE398_COMPACT_LOSS_PROFILE_RESULTS.md) · [Kitchen substage](../phase291_320/PHASE399_RASTER_BACKWARD_PROFILE_RESULTS.md)

## Phase 400 mixed-scene installed renderer

One isolated M4 consumer switched between Kitchen and Room for 1,024 frames. Every recorded frame and the four initial PNGs matched Phase 394. Sampled memory peaks agreed in the first and last warm windows. This qualifies the measured run and fixed fixtures. [Soak](../phase291_320/PHASE400_RENDERER_SOAK_RESULTS.md)

## Phases 401 and 402 SIMD subgroup reduction

Exact raw 17-field partials and full checkpoints passed on both Kitchen and Room states. Median paired complete-step savings were 10.65% and 12.46% in Kitchen and 4.62% and 6.21% in Room. Advance sustained and cold recovery before installed qualification. [Kitchen](../phase291_320/PHASE401_KITCHEN_SUBGROUP_LIVENESS_RESULTS.md) · [Room](../phase291_320/PHASE402_ROOM_SUBGROUP_LIVENESS_RESULTS.md)

## Phase 403 sustained Kitchen qualification

Six fresh workers passed exact recovery and preview on Kitchen seed 20402. Median paired instrumented training time fell 12.93%. Proceed to isolated CPU packaging only. Phase 390 remains the installed control. [Phase 403 audit](../phase291_320/PHASE403_KITCHEN_SUSTAINED_TILES_RESULTS.md)

## Phase 404 private package

Reproducible CPU package passed. [Audit](../phase291_320/PHASE404_SUBGROUP_TILES_WHEEL_RESULTS.md) and [installed Room gate](../phase291_320/PHASE405_INSTALLED_SUBGROUP_TILES_CONTRACT.md). CPU preflight ac3d4e487e4868dda2d0431ceed177a681507e9ae1744b99d3cdce284b06feed passed with zero image reads.

## Phase 405 installed Room

Phase 405 qualified the private opt-in 0.5.0.dev404 subgroup trainer for installed M4 Room continuation from step 117 to 241, five-field PLY and corrected preview. Phase 390 remains the installed compact-loss control. Next freeze a separate Phase 406 installed Kitchen fresh-start test on Phase 393 seed 20403. Extend monitoring through step 600 before admission. No Phase 406 native work has run. [Evidence and decisions](../phase291_320/PHASE405_INSTALLED_SUBGROUP_TILES_RESULTS.md)

## Phase 406 installed Kitchen

Phase 406 passed a fresh installed Kitchen run on seed 20403. The opt-in subgroup trainer used its candidate kernel in all 600 backward calls and matched the complete step-600 checkpoint from all six Phase 393 controls. Next reprofile synchronized complete updates on Kitchen and Room against the Phase 390 compact control before selecting another optimization. [Result and scope](../phase291_320/PHASE406_INSTALLED_KITCHEN_RESULTS.md)

## Phase 407 initial admissions

Three [incomplete admissions](../phase291_320/PHASE407_ADMISSION_READBACK.md) retained. No GPU worker started. Keep Phase 406 and all existing controls unchanged.

## Phases 407 and 408 subgroup profiles

[Four exact states](../phase291_320/PHASE407_408_SUBGROUP_PROFILE_RESULTS.md) route to loss. Screen the fixed 11-tap forward filter.

## Phase 409 forward filter

[All 12 axis comparisons passed](../phase291_320/PHASE409_FIXED_FILTER_RESULTS.md). Check integrated parity before interpreting timing.

## Phase 410 Kitchen and Phase 411 Room

Phases 407–411 identified loss and image VJP as the leading cost and qualified an experimental 11-tap forward filter on four fixed M4 states. Median paired complete-step time fell 20.87% to 30.06% with exact checkpoints. Next freeze a sustained Kitchen comparison and cold restart against the subgroup control, then verify Room recovery before considering a separate private wheel. [Evidence and five-phase review](../phase291_320/PHASE410_411_FILTER_COST_RESULTS.md)

## Phase 412 pre-lease contention

[Two initial attempts](../phase291_320/PHASE412_ADMISSION_READBACK.md) stopped on concurrent project workers. Keep the original six-worker contract unchanged.

## Phase 412 · Sustained Kitchen fixed-filter comparison

The fixed filter reduced median paired instrumented training time by 19.30% on prepared Kitchen seed 20402. All frozen exactness, jitter and cost gates passed. [Sustained Kitchen fixed-filter comparison](../phase291_320/PHASE412_KITCHEN_SUSTAINED_FILTER_RESULTS.md). Proceed to checkout Room cold recovery. Keep the filter opt-in and retain the compact control.

## Phase 413 · Room fixed-filter recovery

Continuous Room training and cold continuation matched the 19-field step-241 checkpoint and corrected preview. [Room fixed-filter recovery](../phase291_320/PHASE413_ROOM_FILTER_RESULTS.md). Build an isolated private development wheel for CPU verification. Room quality remains blocked at 14/15 development poses. All 41 final views remain sealed.

## Phase 414 · Private fixed-filter wheel

Two isolated CPU builds of 0.5.0.dev414 matched byte for byte. The Phase 404 wheel and all 34 inherited project modules remained unchanged. [Private fixed-filter wheel](../phase291_320/PHASE414_FIXED_FILTER_WHEEL_RESULTS.md). Keep dev414 private. Test installed Room cold recovery, export and preview before a fresh installed Kitchen trial.

## Phase 415 · Installed Room fixed-filter recovery

The installed opt-in trainer reproduced Room continuation from step 117 to 241. Corrected preview and all five PLY parameter fields matched, including byte-identical PNG and PLY files. [Installed Room fixed-filter recovery](../phase291_320/PHASE415_INSTALLED_FIXED_FILTER_RESULTS.md). Qualify fresh installed Kitchen seed 20403 using the identical wheel. Retain the Phase 405 and 406 controls.

## Phase 416 · Installed Kitchen fixed-filter fresh start

The private dev414 installed trainer reproduced the complete step-600 Kitchen checkpoint on seed 20403 against Phase 406 and all six Phase 393 controls. [Installed Kitchen fixed-filter fresh start](../phase291_320/PHASE416_INSTALLED_KITCHEN_FILTER_RESULTS.md). Next profile the fixed-filter route on the same two Kitchen and two Room states as Phases 407–408. Use complete-step costs to choose the next target. Preserve all quality budgets and holdouts.

## [Phases 417–418 · Different training bottlenecks on Kitchen and Room](../phase291_320/PHASE417_418_FIXED_PROFILE_RESULTS.md)

- 417 · PASS. Split Kitchen raster backward into its measured substages.
- 418 · PASS. Keep the loss and image gradient as the leading Room target. Require a Room regression check on any Kitchen change.

## [Phase 419 · Kitchen backward breakdown](../phase291_320/PHASE419_FIXED_RASTER_RESULTS.md)

- 419 · PASS. Test alternating subtotal buffers in the tile kernel. Retain order and prove partials before timing.

## [Phases 420–421 · Two-bank tile reduction](../phase291_320/PHASE420_421_BANKS_RESULTS.md)

- 420 · PASS. Synthetic full-array parity supported the Kitchen trial.
- 421 · COST FAIL. Reject the candidate. Withhold the planned Phase 422 Room trial. Keep Phase 401 subgroup tiles.

## [Phase 422 · Kitchen order sensitivity](../phase291_320/PHASE422_PAIRED_COST_RESULTS.md)

- 422 · ROOM BLOCKED · CPU ANALYSIS PASS. Close the two-bank experiment. Both run orders missed the ordinary-state threshold.

## [Phases 423–425 · Exact fixed-filter input gradient](../phase291_320/PHASE423_425_ADJOINT_RESULTS.md)

- 423 · PASS. Select descending source offsets globally. Reject ascending.
- 424 · PASS WITH TAIL CAVEAT. Room passed both median cost gates. Retain the noisy active p90.
- 425 · PASS. Advance to a separate sustained and memory comparison against Phase 409. Keep Phase 414 wheel unchanged.

## [Phase 426 · Two-seed Kitchen score verification](../phase291_320/PHASE426_KITCHEN_ORACLE_RESULTS.md)

- 426 · PASS. Require byte-identical training checkpoints before reusing any grid score. Collect new paired clocks.

## [Phase 427 · Kitchen seed 20402 time to quality](../phase291_320/PHASE427_KITCHEN_CLOCK_RESULTS.md)

- 427 · EXACT PASS · TIMING INCOMPLETE. Withhold the speed claim. Retain all three pairs for budget diagnostics.

## [Phase 428 · Kitchen seed 20403 time to quality](../phase291_320/PHASE428_KITCHEN_CLOCK_RESULTS.md)

- 428 · EXACT PASS · TIMING INCOMPLETE. Withhold the speed claim on the second seed too. Preserve scores and timings for diagnostics.

## [Phases 429–430 · Common budgets and threshold sensitivity](../phase291_320/PHASE429_430_BUDGETS_RESULTS.md)

- 429 · DIAGNOSTIC PASS. Retain all common-budget differences, including four lower halfway SSIM values.
- 430 · DIAGNOSTIC PASS. Keep the original threshold. Neither seed qualified a speed claim.

## [Phases 431–433 · Room training-track recovery](../phase291_320/PHASE431_433_ROOM_GEOMETRY_RESULTS.md)

- 431 · PASS. Reproduced both Phase 397 comparators. Investigate 384 eligible components.
- 432 · INSUFFICIENT. Reject one-omission repair. The center gain is seven against a floor of 15.
- 433 · INSUFFICIENT. Only one additional stable track. Preserve the map and all 14 poses.

## [Phases 434–435 · Disjoint training cameras for Room](../phase291_320/PHASE434_435_ROOM_HOLDOUT_RESULTS.md)

- 434 · SOURCE SCREEN PASS. Test the optimistic bound against the 12 reserved training cameras.
- 435 · INSUFFICIENT. No additional validated midpoint tracks. Preserve the map and withhold development scoring.

## [Phase 436 · Installed renderer control recovery](../phase291_320/PHASE436_RENDERER_CONTROLS_RESULTS.md)

- 436 · PASS. Begin the 4,096-frame four-case duration test before widening the schedule.

## [Phases 437–440 · Installed mixed-scene endurance](../phase291_320/PHASE437_440_RENDERER_RESULTS.md)

- 437 · PASS. Preserve the four-case 4,096-frame duration control.
- 438 · PASS. Eight alternating cases passed the same duration.
- 439 · PASS. Grouping by scene preserved the same eight cases.
- 440 · DIAGNOSTIC PASS. No increase in early-to-late median live plus cache in any case series. Limit conclusions to these schedules.

## [Phase 441 · Physical row bounds and tie controls](../phase291_320/PHASE441_POPULATION_RESULTS.md)

- 441 · PASS. Check the equal-depth tiny raster in checkout and installed consumers before physical expansion.

## [Phases 442–445 · Physical population and depth ties](../phase291_320/PHASE442_445_POPULATION_RESULTS.md)

- 442 · PASS. Advance after the tiny oracle and stable ordering checks.
- 443 · PASS. Four physical copies passed all four cases.
- 444 · PASS. Twelve copies passed both native raster controls.
- 445 · PASS. Fourteen copies passed case 2 only. Keep density and scale claims bounded.

## [Phase 446 · Sustained adjoint control authentication](../phase291_320/PHASE446_ADJOINT_BINDING_RESULTS.md)

- 446 · PASS. Admit the first pair only after the independent preflight. Keep measured costs separate from recovery.

## Phase 447 · Initial contention

[Two incomplete attempts](../phase291_320/PHASE447_ADMISSION_READBACK.md). The second worker never started. Exclude partial arms and keep the original gates.

## [Phase 447 · Sustained Kitchen adjoint comparison](../phase291_320/PHASE447_SUSTAINED_ADJOINT_RESULTS.md)

- 447 · EXACT PASS · COST NOT ACCEPTED. Preserve the fixed-forward control. Exactness permits independent cold recovery. Do not claim a sustained speedup.

## [Phases 448–449 · Exact checkout adjoint recovery](../phase291_320/PHASE448_449_COLD_ADJOINT_RESULTS.md)

- 448 · PASS. Kitchen recovery and public preview matched. Phase 447 timing decision unchanged.
- 449 · PASS. Room recovery and corrected preview matched. Advance to memory readback only.

## [Phase 450 · Matched allocator and process memory](../phase291_320/PHASE450_MEMORY_RESULTS.md)

- 450 · PASS WITH CACHE OBSERVATION. Keep the existing configuration and observation ceiling. Retain the fixed-forward baseline pending consistent speed evidence.

## [Campaign checkpoint through Phase 450](../phase291_320/PHASE450_CAMPAIGN_CHECKPOINT.md)

Phases 417–450 closed with the private dev414 package unchanged. The two-bank tile change missed its cost target. The new filter gradient passed four fixed-state tests and exact Kitchen and Room recovery. The sustained comparison and both Kitchen time-to-quality comparisons exceeded their timing spread limits. Room remains at 14/15 development poses with all 41 final views sealed. The installed renderer matched 12,288 frames across three schedules. Physical row simulations passed up to 57,344 rows on one Room camera using repeated 4,096-row fields. Learned training density remains unchanged. Next investigate timing variability with a counterbalanced design across separate sessions. Freeze run order, dispatch checks and spread limits before collecting new data. Keep the compact pullback in the private fixed-forward package pending sustained evidence.

## Owner reorder after Phase 450 · December 14, 2026

Start with Phase 476, native macOS integration. Follow with end-to-end reconstruction (461–475), production readiness (491–500+), then broader Apple Silicon qualification (451–460). Keep the existing phase numbers and announce each phase when it starts. This supersedes the earlier timing-first recommendation. No phase has started under this order.

## [Phases 476–484 · Native checkpoint viewer](../phase291_320/PHASE476_484_RESULTS.md)

- 476 · PASS. Fixed the native boundary at two 4,096-row SH0 checkpoints and eight training-camera controls.
- 477 · PASS. Authenticated and exported both models and all eight installed previews.
- 478 · PASS. Validated pinned bytes, SPLATGS2 metadata and 19 tensors through EOF in Swift.
- 479 · PASS. Matched all eight independent decoded RGB hashes.
- 480 · PASS. Presented the Room anchor and matched the 384 × 256 AppKit raster.
- 481 · PASS. Navigated both scenes, four cameras and all eight size presets in SwiftUI.
- 482 · PASS. Verified zoom ×2 and Fit. Drag panning is implemented but has no measured accuracy claim.
- 483 · PASS. Matched both checkpoints and rejected a PNG as a model.
- 484 · PASS. Exported all eight original PNGs and refused overwrites.

## [Phases 485–490 · Guarded preview integration and open GPU gates](../phase291_320/PHASE485_490_RESULTS.md)

- 485 · PASS. Pinned native bridge passed both CPU preflights and mock failure checks.
- 486 · INCOMPLETE. Room GPU admission busy. No worker ran.
- 487 · INCOMPLETE. Kitchen CPU checks passed. Fresh render queued behind Room.
- 488 · PASS. Verified busy failure, evidence preservation and rejection of 12 invalid libraries.
- 489 · PASS. Relocated viewer verified eight frames offline.
- 490 · INCOMPLETE. Review recorded. Both live render checks remain open.

## [Phase 490 · Native M4 viewer qualification](../phase291_320/PHASE490_CLOSURE_RESULTS.md)

- 486 · PASS. Room step 241, train-0138, 384 × 256, 147598 interactions.
- 487 · PASS. Kitchen step 600, train-0090, 640 × 480, 647594 interactions.
- 490 · PASS. The private M4 viewer verified eight archived previews. The signed native command also rendered fresh Room and Kitchen controls with exact float, PNG, decoded RGB and AppKit view matches.

## [Phases 461–467 · Registered Room reconstruction inputs](../phase291_320/PHASE461_467_RESULTS.md)

- 461 · PASS. Froze the training-only integration contract.
- 462 · PASS. Verified 251 registered roles and 44,676 points.
- 463 · PASS. Re-estimated all registered poses. Two have fewer than 12 observations.
- 464 · PASS. Rebuilt 16 shards containing 74,022,912 target bytes.
- 465 · PASS. Two packs matched. Seven mutations and output reuse rejected.
- 466 · PASS. Verified warm-start parameters and unchanged calibration with no optimizer carryover.
- 467 · PASS. Bound a fresh four-job CPU preflight to the rebuilt store.

## [Phases 468–475 · M4 recovery, export and native display](../phase291_320/PHASE468_475_RESULTS.md)

- 468 · PASS. Uninterrupted 241-step reference matched Phase 380.
- 469 · PASS. Independent prefix stopped at step 239.
- 470 · PASS. Cold resume through the second edit recovered the entire checkpoint.
- 471 · PASS. Resource and trace verification passed for all four instrumented processes.
- 472 · PASS. All 17 PLY columns matched across 4,096 rows.
- 473 · PASS. Fresh preview matched the native Room control and archive.
- 474 · PASS. Signed viewer verified the staged library, eight view rasters and original exports.
- 475 · PASS. The registered Room workflow rebuilt 251 training images twice, verified poses against the existing sparse map and started from qualified step-121 geometry with fresh optimizer state. Recovery from step 239 reproduced step 241 exactly across 19 tensors, PLY and preview. Original map coverage remains 251/255. No held-out images were read.

## [Room 475A–D · Map diagnosis and training graph](../phase291_320/PHASE475A_D_RESULTS.md)

- 475A · PASS. Authenticated both partial maps and measured the loss of support.
- 475B · REJECTED. Landmark fit failed the transfer criteria.
- 475C · REJECTED. Camera fit failed. No global similarity can meet the frozen criteria.
- 475D · PASS. Expanded the training graph from 1,785 to 4,364 pairs without modifying the original.

## [Room 255/255 · Phases 475E–G](../phase291_320/PHASE475E_G_RESULTS.md)

- 475E · REJECTED. The first graph split and failed the copy check. Retain both models.
- 475D2 · PASS. Verified every training pair and retained all original matches.
- 475E · PASS. Registered 255 cameras in one connected reconstruction.
- 475F · PASS. Refined all views and 76,919 landmarks together.
- 475G · PASS. Room reached 255/255 training cameras in two fresh reconstructions from the same exhaustive matches. Independent audits verified 76,919 landmarks and 657,670 observations in each. Training on the first map reproduced step 255 exactly after a cold restart from 239. All 19 checkpoint tensors and 4,096 × 17 exported PLY fields passed. The recovered training preview remains very blurry. Coverage and recovery are verified. Visual quality remains open. No development or final images were read. The 251-view baseline, native viewer catalog, renderer, defaults and release status are unchanged. Phase 491 has not started.

## December 14 · Research reconciliation after 475G

Phase 491 is next and has not started. Isolate observer imports and confirm unchanged checkpoint and pixel results before timing. Then profile the current M4 paths and compare external designs before choosing one experiment. Keep broader hardware qualification (451–460) last. Announce each phase when it starts. Release and default decisions remain with the owner.

Two mechanisms are established within tested limits, six have partial evidence, two comparisons remain open, nine require specific evidence and one depends on different hardware. [All 20 technology research decisions](../phase291_320/TECHNOLOGY_RESEARCH_RECONCILIATION_2026-12-14.md)

## [Phase 491 · Observer isolation and exact M4 replay](../phase291_320/PHASE491_RESULTS.md)

- 491 · PASS. Direct entry-point calls removed all three reload warnings. Both workflows reproduced their archived checkpoints and pixels. Keep the dependency pins.

## [Phase 492 · Matched M4 timing and attribution](../phase291_320/PHASE492_RESULTS.md)

- 492 · EXACT PASS · TIMING INCONCLUSIVE. Kitchen consistently led in raster backward. Room active spread 1.10367 exceeded 1.10. Preserve every run and resolve measurement before optimizing.

## [Phase 493 · External design comparison and measurement decision](../phase291_320/PHASE493_RESULTS.md)

- 493 · SOURCE REVIEW COMPLETE. Select the Room warmup experiment first. No external timing or adoption claim.

## [Phase 494 · Room warmup stability](../phase291_320/PHASE494_RESULTS.md)

- 494 · EXACT PASS · TIMING INCONCLUSIVE. Sixteen active warmups removed the early-to-late imbalance in all four trials. Worker spread 1.33257 failed 1.10. Retain all runs and investigate host checks.

## [Phase 495 · Host check placement](../phase291_320/PHASE495_RESULTS.md)

- 495 · ASSOCIATED · TIMING INCONCLUSIVE. Keep the numerical controls and defer kernel selection. The timing spike tracks check placement in both states, but neither schedule qualifies.

## [Phases 496–497 · Room support and training quality](../phase291_320/PHASE496_497_RESULTS.md)

- 496 · INSUFFICIENT. Retain 255/255 training registration. Keep development closed pending broader support.
- 497 · PASS · TRAINING ONLY. Two independent runs matched all 765 frames each. Keep population and appearance defaults unchanged.

## [Phase 498 · Room at 6,144 learned points](../phase291_320/PHASE498_RESULTS.md)

- 498 · PASS. Cold recovery reproduced both real edits, 19 fields, final loss and preview. Preserve the smaller control.

## [Phase 499 · Dense Room renderer tails](../phase291_320/PHASE499_RESULTS.md)

- 499 · EXACT · TIMING INCONCLUSIVE. Retain the 1,024-side limit. QHD exceeds both dimension and projected interaction limits.

## [Phase 500 · Private M4 viewer and export qualification](../phase291_320/PHASE500_RESULTS.md)

- 500 · PASS · PRIVATE M4. Preserve both controls and all sealed roles. No distribution, default changes or promotion.

## [501–550 · Interactive 0.6](../phase291_320/PHASE501_550_RESULTS.md)

Private Splat Apple 0.6 (550) added native free flight, orbit and 255 captured camera poses per scene. The installed viewer presented Room at 29.76 FPS and Kitchen at 29.80 FPS at 1280 × 720 on the test M4, above the 15 FPS target on short paths. Keep 640 × 360 available. Both 350,000-splat models improved the four matched training views. Reflections, close-ups and weakly observed surfaces remain limited. No held-out quality or public release claim.

## [Phases 551–555 · v0.65 evaluation baseline](../phase291_320/PHASE551_555_RESULTS.md)

- 551 · PASS. Verified installed 0.6 signature, library, navigation and 720p presentation receipts.
- 552 · INSUFFICIENT. Retain 255 training views and leave development closed. Both maps fail two breadth tests even before rejection.
- 553 · REVIEWED. Authenticate historical Kitchen development observations. Establish Flight quality with its own matched evaluation.
- 554 · PASS · TRAINING ONLY. Edge alignment improves on all four matched training views. Keep PSNR, SSIM, edge and bandpass metrics alongside visual review.
- 555 · FROZEN. Freeze existing path and a new wider path with translation, yaw, vertical movement, approach and zoom.

## [Phases 556–560 · Bounded footprint taper](../phase291_320/PHASE556_560_RESULTS.md)

- 556 · PASS. Verified a hard boundary when projected rectangles are shortened.
- 557 · PASS · EXPERIMENT. Implemented continuous taper on shortened support.
- 558 · PASS · EXPERIMENT. Used opacity-aware conservative bounds and retained work caps.
- 559 · PASS. Independent geometry and order oracle passed. Guarded M4 synthetic error was within one RGB code value.
- 560 · REVIEWED · RETAIN CONTROL. Visible seam reduction with small score losses and slower draws. Keep experimental.

## [Phases 561–565 · Verified bounded Metal training](../phase291_320/PHASE561_565_RESULTS.md)

- 561 · PASS. Independent CPU float64 oracle, numeric gradients and original CPU learner match.
- 562 · PASS · FIXTURE. Verified buffer-resident parameters, target and trace workspace on M4.
- 563 · PASS · FIXTURE. Forward image and exact support matched CPU reference thresholds.
- 564 · PASS · FIXTURE. Deterministic color, opacity and footprint gradients matched CPU tolerances.
- 565 · PASS · FIXTURE. Full replay and cold recovery matched byte-for-byte. Begin higher-resolution preparation before scaling training.

## [Phases 581–585 · Geometry and close-up review](../phase291_320/PHASE581_585_RESULTS.md)

- 581 · REVIEWED. Downweighting 5,227 Room and 1,275 Kitchen candidates did not consistently improve matched anchors.
- 582 · PASS · DIAGNOSTIC. Nearby sparse depths provide a limited witness. Test broader depth and free-view coverage before general cleanup.
- 583 · REVIEWED. Contraction toward well-observed surface normals produced negligible improvements. Retain the existing covariance.
- 584 · REVIEWED. Reducing the background shell opacity worsened three of four matched views. Preserve the shell and require additional training depth evidence for reconstruction.
- 585 · PASS · VISUAL REVIEW. Inspect four novel views using identical positions, different color fits. Geometry limitations still visible.

## [Phases 571–580 · Fixed-budget density and directional color](../phase291_320/PHASE571_580_RESULTS.md)

- 571 · PASS · PROBE. Collect sparse visibility and residual moments under fixed compute and scene bounds.
- 572 · PASS · TRIAL. Split high-residual supported rows while preserving their initial moments.
- 573 · PASS · TRIAL. Reallocate at most 8192 weak rows. Keep 350000 and preserve the shell.
- 574 · RETAIN CONTROL. Density trial did not deliver the predeclared improvement over the original model.
- 575 · DEFERRED. Larger populations exceed the current viewer row cap and require sparse training memory.
- 576 · PASS · RESEARCH. Fit first-order color coefficients on top of the verified 765 assets.
- 577 · PASS. Check known angular fits, stable support and matched constant-color comparator.
- 578 · RETAIN FIRST ORDER. Full-image gains justify first-order validation. Higher orders remain future experiments.
- 579 · PASS · DESIGN. Use 48 bytes per point for twelve float32 coefficients. Bound reads and coefficients.
- 580 · PASS · TRAINING ONLY. Retain first-order direction for native evaluation. Improvement persists at 1024 matched target width.

## [Phases 566–570 · Calibrated progressive training](../phase291_320/PHASE566_570_RESULTS.md)

- 566 · PASS. Prepare and verify all 1530 training targets at native-supported widths.
- 567 · PASS. Preserve 510 world-to-camera transforms and verify intrinsics and RGB digests independently.
- 568 · PASS. Freeze identical per-epoch camera order and 255 updates per arm. Keep matched 384 reference.
- 569 · PASS. Replace materialized rays with numerically exact replay in isolated 640 and 1024 experiments.
- 570 · PASS · SELECT 640. Select epoch four at width 640. Further 640 or 1024 updates missed the earlier anchor quality.

## [Phases 586–590 · Extended training and model selection](../phase291_320/PHASE586_590_RESULTS.md)

- 586 · PASS. Match 255-update epoch budget with pinned order, resource checks and separate candidate stages.
- 587 · PASS. Complete Room 640 and 1024 fits. Use 640 epoch four and verified constant correction.
- 588 · PASS. Complete Kitchen 640 and 1024 fits. Use bare 640 epoch four.
- 589 · DEFERRED. Keep 350000 rows, since reallocation did not meet baseline gain and larger workloads require a sparse trainer.
- 590 · SELECTED. Verify exact assets and preserve the 51-view evaluation scope.

## [Phases 591–600 · v0.65 RC1 and pending presentation qualification](../phase291_320/PHASE591_600_RESULTS.md)

- 591 · PASS · PROFILE. Measure 600 changing 720p draw slots. Capture CPU projection, radix and GPU timings.
- 592 · REVIEWED. CPU projection dominated measured stage times. Prioritize reducing CPU projection work.
- 593 · RETAIN CONTROL. Preserve the current bounded footprint path pending better visual and timing results.
- 594 · PASS · ACCOUNTING. Separate completed and presented frames. Verify rejected, missing and stalled presentation telemetry.
- 595 · BLOCKED · DISPLAY LOCKED. Both scenes passed 720p offscreen. Actual sustained display remains pending on an unlocked Mac.
- 596 · PASS · RC1. Integrate and authenticate the selected 640 Room and Kitchen assets.
- 597 · PASS · REVIEW. Private before-and-after captures and pacing diagnostics are available.
- 598 · PASS · OFFSCREEN. Validate changing frames and GPU pacing at both resolutions. Longer actual presentation remains pending.
- 599 · PASS · PACKAGE. Verify signing, navigation, six negative cases, relocation and clean recovery.
- 600 · RC1 INSTALLED · FINAL PENDING. Build/0.65-rc1 ready for private testing. Final acceptance still requires unlocked on-screen tests.

## [Phases 601–610 · Native 1080p RC2 and bounded UHD results](../phase291_320/PHASE601_610_RESULTS.md)

- 601 · PASS. Verify RC1 package and scene identity.
- 602 · PASS. Select 1920 by 1080 in the isolated app. Keep 720p and 360p available.
- 603 · REVIEWED. Viewport and opacity-aware clipping recovered training detail under the same 48M cap. Keep opt-in for native followup.
- 604 · PASS OFFSCREEN · DISPLAY PENDING. Verify both 1080p outputs and independent timing. Locked display blocks on-screen test.
- 605 · PASS · RC1. Install the signed scalar 1080p app in Build/0.66-rc1.
- 606 · PASS. SIMD planner exact and faster in CPU sweep and paired offscreen comparison.
- 607 · DISPLAY PENDING. Prepare both 36 and 72 Hz pacing modes. Actual presentation remains unmeasured.
- 608 · PASS · OFFSCREEN. Verify 3840 by 2160 captured frames and resource bounds in both scenes.
- 609 · REVIEWED. Reject interactive 4K promotion due to coverage loss and lower matched scores.
- 610 · RC2 INSTALLED · DISPLAY PENDING. Install signed SIMD candidate and document the remaining display and coverage gates.

## [Phase 611 · Visual quality triage](../phase291_320/PHASE611_RESULTS.md)

- 611 · REVIEWED · TRAINING ONLY. The first 1080p fidelity review favored viewport-aware bounds over the current uniform work clamp. The narrow, compensated rim fade reduced the corrected straight-edge proxy by 14.4% against the clipped comparator while SSIM fell 0.0039, so keep it experimental. Photo-fit residuals are concentrated in a minority of pixels and associated with weak depth support. Next confirm the viewport-aware candidate in native captures and test localized multi-view geometry refinement before choosing another build.

## [Phase 612 · Native viewport-aware coverage](../phase291_320/PHASE612_RESULTS.md)

- 612 · PASS · EXPERIMENT. The clipped-only native planner improved all four matched 1080p anchors under the same work bound. Retain it for quality follow-ups and keep 720p as the reference.

## [Phase 613 · Local training depth sweep](../phase291_320/PHASE613_RESULTS.md)

- 613 · PASS · ESTIMATOR ONLY. Advance small photometrically checked depth candidates. No scene-asset promotion from the estimator.

## [Phase 614 · Local interpolated splat relocation](../phase291_320/PHASE614_RESULTS.md)

- 614 · REVIEWED · REJECT TREATMENT. Both scenes regressed on global and masked render metrics. Retain the parent models and diagnose visible splat contributions before another geometry mutation.

## [Phase 615 · Visible contribution audit](../phase291_320/PHASE615_RESULTS.md)

High-residual pixels draw markedly more weight from the synthetic background shell and have lower coverage at all four sampled anchors. Trace the shell’s visible color contribution first in a bounded, matched experiment.

## [Phase 616 · Bounded shell color](../phase291_320/PHASE616_RESULTS.md)

The small shell-only fit passed both scene gates. Retain as evidence for a broader train-only fit with per-row multi-view support. Keep the installed assets.

## [Phase 617 · Multi-camera shell color](../phase291_320/PHASE617_RESULTS.md)

Keep the qualified assets. The wider shell-only fit improves the direction of the error but falls below the frozen impact thresholds in both scenes. Next test whether limited, independently supported foreground coverage can improve the worst visible regions.

## [Phases 625–632 · Independent visual audit](../phase291_320/PHASE625_632_RESULTS.md)

- **625 · PASS · DIAGNOSTIC.** Freeze 12 reserved views per scene in three pose-distance strata, disjoint from recent scoring and the foreground pilot.
- **626 · PASS · CALIBRATION.** Verify exact extrinsics, prepared crop and float32 corner offsets below 0.25 pixel.
- **627 · PASS · REPLAY.** Replay the 1024 parent and historical 1080 clipped anchors byte-exactly. Compare three arms on the diagnostic panel.
- **628 · MEASURED.** Mixed foreground and shell regions and low alpha recur among the error-heavy regions in both scenes.
- **629 · MEASURED.** Worst tile deciles concentrate 58.46% and 43.51% of clipped 1080 error in Room and Kitchen.
- **630 · MEASURED.** Viewport-aware allocation improves 1080p on all 24 sampled views. The 1024 route still scores higher on every sampled view under the fixed budget.
- **631 · PASS · PROXY.** Signed native versus CPU residual correlation exceeds 0.998 on all four anchors.
- **632 · REVIEWED.** Prioritize visible coverage in mixed foreground and shell regions under the existing footprint and resource cap. Keep both baselines and document the CPU and training scope.

## [Phases 618–624 · Foreground opacity fit](../phase291_320/PHASE618_624_RESULTS.md)

- **618 · PASS · DIAGNOSTIC.** Find 47,323 supported gap pixels across two Room anchors and 148,356 across the two Kitchen anchors.
- **619 · PASS · FROZEN.** Seal 16 fit and 12 reserved scoring cameras per scene, the mask and thresholds before candidate scoring.
- **620 · PASS · FIT.** Generate bounded existing-foreground opacity fits for 3,659 Room and 4,096 Kitchen interpolated rows.
- **621 · PASS · CONTROL.** Generate equal-count disjoint shuffled controls within the same supported pool and verify exact increment count and unchanged footprints.
- **622 · FAIL · EFFECT.** Room gains 0.0399303 dB and cuts masked MAE 1.79%. It misses both effect thresholds.
- **623 · FAIL · EFFECT.** Kitchen gains 0.0363315 dB and cuts masked MAE 1.13%. Structural similarity also falls.
- **624 · REVIEWED · REJECT TREATMENT.** Retain the qualified models. A fixed opacity gain on supported interior splats is insufficient. Separate projection allocation from missing surface support for remaining errors.

## [Phases 633–635 · Matched native qualification](../phase291_320/PHASE633_635_RESULTS.md)

- **633 · PASS · PREFLIGHT.** Authorize exact signed M4 jobs only through the single shared guard. All 20 CPU inventories passed.
- **634 · PASS · PIXEL PARITY.** Both scenes reproduced all six motion or anchor captures per scene byte-for-byte at 720p.
- **635 · PASS · FIRST DISPLAY PASS.** Both signed packages exceeded 30 presented FPS overall and in every 150-slot window at rendered 1920 × 1080, in the first scripted pass.

## [Phases 636–650 · Native qualification and private build checkpoint](../phase291_320/PHASE636_650_RESULTS.md)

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

## [Phase 652 · Localized source-photo support](../phase291_320/PHASE652_RESULTS.md)

- **652 · REVIEWED · NO GEOMETRY CANDIDATE.** Two source-photo probes found no depth proposals passing the fixed eligibility gates. Retain both assets and investigate coverage allocation separately.

## [Phase 653 · Spot-specific render allocation](../phase291_320/PHASE653_RESULTS.md)

- **653 · REVIEWED · REJECT TREATMENT.** Small local mean error gains fell short, edges worsened and four full-frame PSNR checks regressed. Keep preview and scene assets unchanged.

## [Phase 651 · Repeated 1080p qualification and private preview](../phase291_320/PHASE651_RESULTS.md)

- **651 · PASS · PRIVATE PREVIEW.** Verified 1080p 30 FPS repeat and relocated 720p navigation tour. Added the isolated signed 0.66 RC3 preview and kept all five prior builds.

## [Phase 654 · Kitchen depth-layer contributions](../phase291_320/PHASE654_RESULTS.md)

- **654 · PASS · DIAGNOSTIC.** Rear color reaches the bulldozer and tabletop through incomplete near-layer opacity. Follow with a small selected opacity test while protecting neighboring surfaces.

## [Phase 655 · Localized Kitchen opacity pilot](../phase291_320/PHASE655_RESULTS.md)

- **655 · PASS · CPU PILOT.** A localized opacity increment improves supported Kitchen surfaces and reduces rear color on four views while staying inside protected controls. Advance sealed assets to native comparison before any install.

## [Phase 656 · Native opacity qualification held](../phase291_320/PHASE656_RESULTS.md)

- **656 · BLOCKED · GPU CONTENTION.** CPU package and native parent passed. Two guarded candidate admissions ended with zero workers. Native quality/cadence/tour remain pending and no new preview was installed.

## [Phase 656 retry · Qualified Kitchen opacity preview](../phase291_320/PHASE656_RETRY_RESULTS.md)

- **656R · PASS · PRIVATE PREVIEW.** Native image gates, 1080p pacing and relocated navigation passed. Installed private RC4 separately with validated Kitchen opacity assets.

## [Phase 658 · Separate Living Room test preparation](../phase291_320/PHASE658_RESULTS.md)

- **658 · PASS · HOLDOUT PREPARATION.** Freeze 24 independent time samples from the separate flythrough with no training overlap or evaluation-driven selection.

## [Phase 657 · Initial Living Room sparse reconstruction](../phase291_320/PHASE657_RESULTS.md)

- **657 · REVIEWED · PARTIAL MAP.** Use the best verified train-only 79-camera component as the initial partial model and keep the separate flythrough out of matching and reconstruction.

## [Phases 659–660 · Initial Living Room model and flythrough outcome](../phase291_320/PHASE659_660_RESULTS.md)

- **659 · PASS · PARTIAL CPU MODEL.** Fit and export a 42,390-splat model using 79 verified training-only cameras. A calibrated alternate did not broaden the usable subset.
- **660 · INCOMPLETE · HELD-OUT POSES.** Two frozen localization methods certified zero of 24 separate flythrough frames. Record coverage failure and retain private training-view illustrations without claiming held-out quality.

## [Phase 661 · Living Room source sharpness and bridge intake](../phase291_320/PHASE661_RESULTS.md)

- **661 · PASS · DIAGNOSTIC.** Confirm extensive blur in the initial JPEGs. Preserve all original photos and stage 857 interleaved training-video frames for geometric registration only.

## [Phase 663 · Full-resolution replacement photo audit](../phase291_320/PHASE663_RESULTS.md)

- **663 · PASS · LIMITED IMPROVEMENT.** Publish 15 independently better native 4K frames separately. They all remain in the blurred grade, and all 286 originals are preserved.

## [Phases 662 and 664 · Expanded Living Room geometry and evaluation gate](../phase291_320/PHASE662_664_RESULTS.md)

- **662 · PASS · ORIGINAL-CAMERA COVERAGE.** Registrations increased to 250 originals and 248 reached the original-only landmark support threshold. Verified expanded map saved separately.
- **664 · INCOMPLETE · EVALUATION PREFLIGHT.** Only two of 12 train-control poses passed the frozen sanity gate. Leave flythrough sealed and do not generate image quality scores.

## [Phase 665 · Expanded Living Room fit and PLY export](../phase291_320/PHASE665_RESULTS.md)

- **665 · PASS · PRIVATE PLY.** Fit the 248 supported originals and verify a separate 147,442-splat expanded PLY.

## [Phase 666 · Living Room free-flight preview](../phase291_320/PHASE666_RESULTS.md)

- **666 · PASS · PRIVATE PREVIEW.** Installed private 0.66 RC5 preview with the expanded Living Room as the third free-flight scene. Signed package and navigation gates passed. Guarded 720p on-screen tour displayed 119/120 Room, 120/120 Kitchen and 120/120 Living Room frames. The two GPU leases closed and all seven prior builds were preserved.

## [Phase 667 · Living Room flythrough camera matching](../phase291_320/PHASE667_RESULTS.md)

- **667 · INCOMPLETE · EVALUATION PREFLIGHT.** All-camera reference retrieval improved fixed train-control acceptance from 2 to 7 of 12. Every accepted pose cleared the exact-track and geometry checks. This fell one short of the predeclared 8/12 gate. The separate flythrough stayed sealed and no image scores were produced.

## [Phase 668 · Living Room flythrough qualification](../phase291_320/PHASE668_RESULTS.md)

- **668 · PASS · TRAINING GATE / LIMITED HELD-OUT.** The fixed training gate passed at 9/12 with all sanity checks. The separate 24-frame flythrough localized one frame. Its paired 640 × 360 CPU render scored 15.05 dB for the Phase 665 fit and 11.93 dB for its seed. Flythrough-wide appearance remains unqualified.

## [Phase 669 · Living Room temporal flythrough localization](../phase291_320/PHASE669_RESULTS.md)

- **669 · PASS · TWO SCORED FLYTHROUGH FRAMES.** Short-range temporal landmark tracking preserved the original pose and recovered one additional qualified pose. Paired CPU scoring now covers 2/24 fixed Living Room flythrough frames, up from 1/24. The Phase 665 fit improved pooled PSNR from 11.73 to 14.92 dB on those two adjacent frames. Flythrough-wide quality remains unqualified.

## [Phase 670 · Living Room flythrough camera matching](../phase291_320/PHASE670_RESULTS.md)

- **670 · PASS · FOUR SCORED FLYTHROUGH FRAMES.** Independent short-hop anchors recovered two new poses toward the beginning and middle of the frozen Living Room clip. Paired CPU scoring increased from 2/24 to 4/24 samples, retaining both Phase 669 poses and per-frame scores exactly. Pooled PSNR improved from 12.10 dB for the seed to 14.74 dB for the Phase 665 fit on those four frames. Twenty samples remain unscored.

## [Phase 671 · Living Room flythrough camera matching](../phase291_320/PHASE671_RESULTS.md)

- **671 · COMPLETE · NO ADDITIONAL FLYTHROUGH POSES.** The independent anchor method improved known-pose controls from 4/12 to 6/12 and completed the fixed flythrough retest. None of the 20 unscored samples qualified, so coverage stays at 4/24 with all Phase 670 poses and scores preserved. Seventeen targets lacked a qualified anchor and three lacked sufficient landmark support through the hop.

## [Phase 672 · Living Room landmark support for camera matching](../phase291_320/PHASE672_RESULTS.md)

- **672 · COMPLETE · NO ADDITIONAL FLYTHROUGH POSES.** Bridge-supported matching improved the fixed known-pose gate from 9/12 to 10/12. The frozen held-out retest recovered none of the 20 unscored targets, so the four Phase 670 poses and scores were preserved. Thirteen targets lacked 50 candidate pairs, and the remaining seven fell short of 50 valid inliers.

## [Phase 673 · Living Room bridge and tracking fusion](../phase291_320/PHASE673_RESULTS.md)

- **673 · COMPLETE · FUSION QUALIFICATION HELD.** Bridge-assisted auxiliary matching improved the fusion control count from 6/12 to 7/12. The additional pose also passed with bridge-aware descriptors alone, so the predeclared complementary-recovery gate did not open. The separate flythrough was left sealed for this arm and the four existing paired scores were preserved.

## [Phases 674–700 · Living Room engineering campaign](../phase291_320/PHASE674_700_RESULTS.md)

- **674 · PASS · METADATA AUDIT.** Independently traced the remaining twenty rejected samples to candidate and inlier scarcity. Thirteen never supplied fifty pairs; all twenty lacked fifty inliers. Six previous qualified auxiliary anchors could not transfer sufficient support.
- **675 · PASS · WORLD-ATLAS AUDIT.** Verified 20,215 additional geometrically supported original-world landmarks, including 6,019 bridge-only; 83,637 observations across the connected reference set. Old 70,582 coordinates remain exact.
- **676 · PASS · SOURCE AND MAP ADMISSION.** Frozen full-world matcher consumed the audited additional-landmark index. Independently verified exact original transforms, original-world descriptor linkage, and the additional-point and known-truth gates.
- **677 · PASS · ADDITIONAL LANDMARK TRAIN GATE.** Ten of twelve controls passed, preserving nine. The recovered known pose had 53 inliers, four using additional world-point IDs, 3.1813 px p95 and 51/53 exact full-map track identities.
- **678 · COMPLETE · NO NEW FLYTHROUGH POSES.** Ran the frozen full-world matcher on all twenty missing samples. Maximum inliers increased from 33 to 40, but zero new poses qualified. Four prior poses preserved.
- **679 · PASS · SUPPORT COMPARISON.** Independent paired metadata comparison confirmed positive additional-world candidate support in 19/20 targets. Maximum candidate/inlier counts increased to 122/40; seven targets in each arm had fifty candidate pairs and none qualified.
- **680 · PASS · SOURCE QUALIFICATION.** Full-world point-level matcher passed independent source, coordinate, exact ten baseline and truth-gate review; retained original world/poses and requires eleven accepted controls.
- **681 · COMPLETE · POINT-LEVEL GATE HELD.** Ten prequalified controls reproduced; no added control reached the unchanged gate of eleven. Highest support for remaining controls was 32 and 22 inliers. No heldout retest.
- **682 · PASS · LOCALIZATION CAMPAIGN DISPOSITION.** Revalidated all campaign evidence, both full and trim maps, additional index, Phase665 fit/seed/cameras, exact four prior poses/scores, and RC5 signature. New point-level gate held.
- **683 · PASS · TRAIN APPEARANCE BASELINE.** Sixteen fixed original training comparisons measured 14.2363 dB at 384×216 and 12.8516 dB at 640×360. Ninety-six refinement and eight locked confirmation views fixed.
- **684 · PASS · EXACT CPU REPLAY.** Reproduced all 147,442 Phase665 splat records byte for byte with the historical training packet and learner.
- **685 · PASS · RGB-ONLY TRAIN ARM.** RGB-only refinement improved fixed 640×360 train-development PSNR from 12.85162 to 12.96709 dB; 137,610 RGB rows changed, with position, opacity, and covariance exact.
- **686 · PASS · FULL LOW-RES TRAIN ARM.** Conservative RGB, opacity and covariance refinement improved 640×360 train-development PSNR to 13.13952 dB with exact positions and positive-definite covariance.
- **687 · PASS · HIGH-RES TRAIN ARM.** Fixed high-resolution fitting improved 640×360 development PSNR to 13.412006 dB and SSIM to .528688, preserving original positions and SPD.
- **688 · PASS · ROBUST TRAIN ARM.** Robust high-resolution refinement reached 13.326016 dB on the fixed train-development views while preserving original positions and SPD.
- **689 · PASS · PRIVATE PLY EXPORT.** Fixed development ranking chose 687 and exported an independently roundtrippable 147,442-splat PLY preserving positions; exact candidate model and export hashes recorded.
- **690 · PASS · LOCKED TRAIN CONFIRMATION.** Eight reserved incremental-training controls improved PSNR from 16.70960 to 17.50063 dB (+.79103), SSIM .58419 to .59845 and visibility .89771 to .91263. Prior P665 trained on these images; no heldout claim.
- **691 · PASS · BASELINE CUSTODY.** Independently pinned previous map, fit, four accepted poses, their render outputs and both RC5 Living Room assets without opening evaluation images.
- **692 · PASS · INDEPENDENT LOCALIZATION AUDIT.** Recomputed exact 12 geometry receipts, controls, full atlas comparisons and fixed 4/24 closure; no additional test beyond qualified run.
- **693 · PASS · INDEPENDENT MODEL AUDIT.** Recomputed all eight appearance receipts and selection. All positions and cameras exact; all covariance eigenvalues positive; PLY independently roundtripped, and confirmation aggregates replicated.
- **694 · PASS · INDEPENDENT RENDER REGRESSION.** Eight different original controls excluded from incremental fitting improved 640×360 pooled PSNR from 13.75694 to 14.24180 dB, SSIM .551421 to .570170 and coverage .827965 to .852081.
- **695 · PASS · HISTORICAL APP INTEGRITY.** Eight installed historical previews, 102 non-Finder files and all strict deep signatures verified unchanged against sealed manifests.
- **696 · PASS · INPUT NEGATIVES.** Relocated signed RC5 positive verification and ten expected input rejections passed. Installed assets unchanged; no GPU.
- **697 · PASS · SIGNED STAGED PACKAGE.** Staged signed build 700, exactly updated Living Room model/pin and version. Clean verify/navigation and eight negatives passed; initial compiler cache failure recovered with a writable cache.
- **698 · PASS · RELOCATED CANDIDATE.** Independent space-containing relocation verified signed three-scene entry, navigation, ten expected rejects and recovered verification; all installed and staged file bytes preserved.
- **699 · PASS · GUARDED NATIVE QUALIFICATION.** 720p Living Room offscreen benchmark and actual 3-scene displayed tour pass. First tour admission closed with zero workers due to GPU busy; retry admitted 15/15%, all leases closed. Room 29.8058, Kitchen 29.5210, Living Room 29.7522 FPS.
- **700 · PASS · QUALIFIED PRIVATE RC6 PREVIEW.** Four fixed matched flythrough views improved paired old fit to candidate PSNR 14.73861→15.30128 dB and SSIM .533164→.545042, with prior scores exactly reproduced. Installed private RC6 side-by-side after independent native and image evidence, preserving eight earlier builds.
