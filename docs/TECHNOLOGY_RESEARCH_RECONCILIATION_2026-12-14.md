# Technology research decisions through Phase 550

## v0.66 RC2 · 1080p qualification

Private v0.66 RC2 defaults to 1080p for Room and Kitchen. Signed M4 offscreen draws reached 150.90 and 146.51 FPS with byte-identical captures versus RC1. The display stayed locked, so 30 and 60 presented FPS remain pending. Both scenes produced 4K offscreen frames, with significant coverage and quality losses under the current work cap. Keep 4K experimental and 720p available. [Evidence and build status](https://github.com/KingdomDesignsConsulting/splat-apple/blob/f12e69f875c4d5f61bca31c32e91f03d1f42abd8/Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration/phase291_320/PHASE601_610_RESULTS.md).

December 14, 2026 · Original planning record through 475G

## v0.65 RC1 checkpoint

Splat Apple 0.65 RC1 is installed privately and verified at both resolutions offscreen. The selected 640-pixel fits improve the 51-view training comparison, with pooled PSNR gains of 0.726 dB in Room and 1.084 dB in Kitchen over the v0.6 base. Sustained displayed 720p at 30 FPS and final v0.65 signoff remain pending an unlocked display. [Model selection](https://github.com/KingdomDesignsConsulting/splat-apple/blob/707623bf4098f54d0a4ad194d68d15c41260f4a0/Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration/phase291_320/PHASE586_590_RESULTS.md) · [Flight and package results](https://github.com/KingdomDesignsConsulting/splat-apple/blob/707623bf4098f54d0a4ad194d68d15c41260f4a0/Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration/phase291_320/PHASE591_600_RESULTS.md)

## v0.65 experiments through Phase 565

Room development eligibility remains blocked by spatial coverage. The wide 720p taper reduced visible seams but lost 0.06–0.26 dB across four training views and increased draw time, so it remains experimental. The bounded Metal learner matched CPU tolerances and passed exact fresh replay and cold restart on M4. Phase 566 starts with higher-resolution training preparation. The sustained displayed 30 FPS target remains a later qualification. [Visual tests](https://github.com/KingdomDesignsConsulting/splat-apple/blob/f57ccab75ac6c544988ecbce631531a8b47ee595/Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration/phase291_320/PHASE556_560_RESULTS.md) · [Training tests](https://github.com/KingdomDesignsConsulting/splat-apple/blob/f57ccab75ac6c544988ecbce631531a8b47ee595/Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration/phase291_320/PHASE561_565_RESULTS.md)

## Update through Phase 550

Private Splat Apple 0.6 (550) added native free flight, orbit and 255 captured camera poses per scene. The installed viewer presented Room at 29.76 FPS and Kitchen at 29.80 FPS at 1280 × 720 on the test M4, above the 15 FPS target on short paths. Keep 640 × 360 available. Both 350,000-splat models improved the four matched training views. Reflections, close-ups and weakly observed surfaces remain limited. No held-out quality or public release claim.

Retain all 20 original research IDs. Interactive native Metal progress informs SA-R01, SA-R12 and SA-R15. The training-only comparisons do not establish development quality. The separate viewer does not change the qualified training renderer or lift its dimension limits.

## Earlier Phase 500 review

The private M4 viewer reproduced both installed renders and all eight recorded previews. The 4,096-point PLY matched the archived export. Room retained 255/255 training cameras, but the development screen missed spatial coverage at 25% and in the stable subset. Two runs reproduced all 765 training frames each. The 6,144-point model recovered exactly. Host checks shifted training spikes. Wide preview p99 varied 11.9%, above the 10% tolerance. QHD exceeded both limits and was never dispatched. No kernel, model, dependency, default or release was promoted.

## Earlier Phase 493 review

Phase 491 removed three observer reload warnings and reproduced both Room checkpoints and previews. Phase 492 verified 192 synchronized M4 updates. Kitchen consistently ranked raster backward first. Room’s active-state worker spread was 1.10367× against the 1.10× limit, so its timing remains inconclusive. Phase 493 compared external source designs. No external speed comparison qualified. Review flight quality with the owner before assigning a new version. Investigate low-support surfaces, calibrated view-dependent appearance and close-up clipping with held-out evidence. Room development scoring still requires rank 300 support and 15/15 approved poses. Keep 451–460 last, share the GPU between guarded runs and announce each phase. No public release or package promotion.

The following assessment records the pre-491 decisions. The 500 update supersedes its execution order.

The [December 11 advisory](https://github.com/KingdomDesignsConsulting/splat-apple/blob/49e7084f8f75ce6b0521bc1ca84cf053262f5d8f/docs/TECHNOLOGY_RESEARCH_2026-12-11.md) proposed 20 campaigns. The [original assessment](https://github.com/KingdomDesignsConsulting/splat-apple/blob/1f86db522ceef04538dac6bee2f77304fe7e0c4d/Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration/phase291_320/TECHNOLOGY_RESEARCH_ASSESSMENT_2026-12-11.md) reviewed them through Phase 402. This update retains those decisions and uses the [experiment ledger](https://github.com/KingdomDesignsConsulting/splat-apple/blob/1f86db522ceef04538dac6bee2f77304fe7e0c4d/Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration/phase321/EXPERIMENT_LEDGER.md) through 475G. The original impact and risk estimates are hypotheses. No external numbers are reproduced here as M4 results.

## Engineering order after Phase 500 · December 14, 2026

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

## Decisions by research ID

Established in scope means a bounded mechanism passed. Partial means related work exists with gaps. Open means the proposed comparison lacks a qualifying result. Conditional work requires the trigger in its row. Deferred work needs different hardware.

### 491–493 · Benchmarking and dependency controls

| Research campaign | Status | Evidence and limits | Next decision |
| --- | --- | --- | --- |
| **SA-R03** PERF-GS, msplat, SplatX comparison | Open | 401 explicitly drew on SplatX Metal subgroup liveness while preserving local arithmetic. No controlled three-engine M4 comparison was found. | Pin PERF-GS, msplat and SplatX revisions and review licenses. Compare supported M4 workloads with identical settings. Record incompatible stages and unsupported backends separately. |
| **SA-R05** GPU hardware-counter profiling | Partial | Software timings in 398–399 and 417–419 identified raster backward on Kitchen and loss on Room. Timing spread blocked 427, 428 and 447. Hardware counters remain unverified. | Measure counterbalanced, synchronized full updates first. Capture traffic, atomics, occupancy and stalls where supported. Measure capture overhead separately and label missing counters. |
| **SA-R08** MLX dependency qualification | Partial | 414–416 qualified a private stack with MLX and MLX-Metal 0.32.4. 468–475 exposed observer import warnings. The advisory’s 0.32.5 candidate remains unqualified. | Isolate the observer first. Record Python, macOS, MLX, MLX-Metal and MLX3D pins. Change one dependency at a time in separate installs and verify rollback, checkpoint and pixel parity. |

### 494–495 · Native Metal training

| Research campaign | Status | Evidence and limits | Next decision |
| --- | --- | --- | --- |
| **SA-R01** Fused SSIM, L1 and image VJP | Partial | 387–390 compacted the loss pullback and 409–416 qualified fixed filters. Room was loss-led at 418. The adjoint recovered at 448–449, but 447 spread was 1.1112 against 1.10. Cached targets previously changed dynamic outcomes. | Compare SprintGS and fused-ssim designs against the fixed filter. Require matching borders, stopped target gradients, image derivatives, edits and stable whole-step savings. |
| **SA-R02** Native Metal projection and VJP | Partial | Metal already handles directional components. 381–383 projection reuse passed exact recovery but missed Kitchen’s 0.98 cost gate at 0.98706. The full native derivative remains open. | Profile larger learned populations. Only if projection leads, test an isolated Metal VJP against finite differences and all parameter gradients, including clipped cases. |
| **SA-R04** SIMD-group gradient aggregation | Established in scope | SIMD sums already exist. 401–402 added a dead-group check preserving 17-field partials. 403 saved 12.93% median paired instrumented Kitchen time. 420–422 rejected two banks at 0.99370 against 0.98. | Keep the qualified subgroup path as control. Reopen reduction only with new evidence of contention and a different mechanism. Require exact partials and cross-scene recovery. |
| **SA-R06** Fused backward projection and Adam | Conditional | 382 established exact optimizer comparisons. 475G protects checkpoint continuity across edits. Neither establishes a fused update. | After SA-R02, isolate one backward-to-Adam boundary. Verify gradient order, moments, row changes, cancellation and cold restart before timing. |
| **SA-R07** HiGS-inspired load balancing | Conditional | 419 located expensive Kitchen tile partials. The two-bank result did not establish that imbalance was the cause. | Measure work distribution and idle lanes. Test HiGS-style redistribution only on measured skew. Preserve sorting, ties and reduction order. |
| **SA-R14** GPU-resident training state | Partial | 198 tested resident MLX optimizer state. 341–345 bounded streaming and 475G verified restart. Host-managed edits and cross-stage synchronization still need measurement. | Measure transfers and synchronization. Move one buffer boundary behind the opt-in API. Check resource lifetime, checkpoint publication, interrupted writes and peak memory. |

### 496–497 · Reconstruction quality

| Research campaign | Status | Evidence and limits | Next decision |
| --- | --- | --- | --- |
| **SA-R09** Second-order optimization | Conditional | 475G provides an Adam recovery reference. No matched-quality second-order win is established. | Start with fixed populations, a separate optimizer identity and matched memory accounting. Require lower elapsed time at equal quality across seeds before adding edits. |
| **SA-R11** FastGS/SSF-GS population policies | Conditional | 441–445 duplicated rendering rows. 475G ended with 4,096 learned rows. Neither demonstrates learned scale or an optimal population policy. | Compare FastGS and SSF-GS policy ideas separately against the frozen policy. Record births, deaths, active rows, memory, quality and exact same-policy restart. |
| **SA-R17** Progressive SH scheduling | Conditional | 287–290 found lower final PSNR and SSIM in four SH1 trials. Phase 369 directional gradients are a separate change. 475G used SH0. | Keep SH0. Require a measured appearance limitation before testing progressive schedules. Version activation state, test restart across degree changes and measure quality per byte. |
| **SA-R19** Redundancy-aware training-view selection | Conditional | 324 tested ordering, not omission. 475G used all training views. Room’s older development localization remains 14/15. | Protect the 255-view control. Test redundancy-aware ordering before sampling fewer views. Preserve role membership and rare camera coverage. Compare equal-time and equal-update quality. |

### 498–499 · Scale and memory

| Research campaign | Status | Evidence and limits | Next decision |
| --- | --- | --- | --- |
| **SA-R12** Mixed-precision scene storage | Conditional | 450 measured allocator and process memory. 475G verified full checkpoint and PLY fields. These controls do not establish reduced precision accuracy. | Measure which arrays dominate. Vary one storage type at a time. Retain full-precision accumulation and optimizer controls. Check drift and compatible restore. |
| **SA-R13** Sparse active-tile execution | Conditional | 189’s exact hierarchy was slower. Phase 373 compaction cost ratios were 0.86142 on Kitchen and 1.69461 on Room. Both scenes had to clear 0.95. | Require a sparse workload and measure compaction, sorting and dispatch costs together. Compare dense fallback, empty tiles, tie order and full-frame parity. |
| **SA-R16** Bounded training-image streaming | Established in scope | 341–345 authenticated 16-view shards and cold restart. 475G verified 255 targets totaling 75,202,560 bytes. | Reuse streamed v3. Extend resolution and view count independently. Verify bounded resident memory, shard corruption rejection, sampler order and restart at boundaries. |
| **SA-R18** Automated kernel configuration search | Conditional | 101–102 swept scatter settings and 153 retained the existing kernel. 420–422 rejected a tile variant. There is no general tuning qualification. | Only after profiling produces stable pairs, freeze a small legal parameter grid and a separate confirmation workload. Include compilation costs and keep a deterministic fallback. |
| **SA-R20** Dense QHD tail-latency reduction | Open | Earlier synthetic QHD trials retained Phase 155 at 190. 437–440 verified 12,288 frames and 441–445 repeated physical rows. Dense learned QHD tails remain open. | Benchmark real learned scenes at 2560 × 1440 within existing limits. Record frame parity, p50/p95/p99, worst frame, memory and contention. Report capacity refusals separately. |

### 500+ · Production readiness

| Research campaign | Status | Evidence and limits | Next decision |
| --- | --- | --- | --- |
| **SA-R15** SPZ, glTF, RealityKit interoperability | Partial | 354 and 475G verify checkpoint-to-PLY export. 476–490 cover the private viewer and signed controls. SPZ, glTF and RealityKit remain separate. | Specify axes, units, SH conventions, color, covariance and opacity. Qualify each adapter separately with round trips and independent renders. Report lossy formats explicitly. |

### 451–460 last · Broader Apple Silicon

| Research campaign | Status | Evidence and limits | Next decision |
| --- | --- | --- | --- |
| **SA-R10** M5 neural accelerator backend | Deferred | M4 qualification cannot establish M5 behavior. The advisory reports uncertain benefit. | Only on separately authorized hardware, verify feature availability, numerical behavior, fallback and whole-step benefit. Keep the M4 path. |

## How to choose the next experiment

1. **Protect the controls.** For 491 reproduce the observer warning on the original affected path. Compare an isolated import fix with its own control, including CLI behavior, checkpoint bytes, 19 tensors, descriptor, float frame, PNG and decoded RGB. Check the clean 475G path for regression. Keep v3 replay, experimental v4 training and installed renderer measurements separate. A failure returns to correctness.
2. **Get credible timings.** Freeze workload, worker versions, warm-up, paired order, sample count, spread and cost gates before running. Preserve earlier thresholds for repeated work. Measure synchronized whole steps and install-to-output time separately. Never add overlapping stage times. Retain incomplete and failed attempts. Unstable pairs cannot support a speed claim. Screen msplat, PERF-GS, SplatX, SprintGS, fused-ssim and HiGS for compatible mechanisms and license terms before reuse. No runtime dependency change is implied.
3. **Use the leading cost on each scene.** Recheck Kitchen tile partials and Room loss on current inputs. Record active and total rows, tile associations, evaluated and blended pixels, allocation peaks, unified memory, thermal state and GPU contention. Measure any counter overhead separately. Prefer an isolated improvement with end-to-end savings and no regression on the other scene. Keep MLX as fallback behind the existing API. Preserve checkpoint transactions, interrupted recovery and rollback.
4. **Separate coverage from quality.** The repaired training map has 255/255 cameras twice. Its 255-step preview is blurry. The older development result remains 14/15. Before development scoring, require independent distributed training support for rank 300 and revalidate all 15 poses on the repaired map under the original gates. Keep all 41 final views sealed. No new data access is authorized here.
5. **Evaluate changed objectives separately.** Match scene, split, calibration, initialization, seeds, resolution, population policy and objective except for the single declared change. Compare equal updates, equal time and time to matched quality across seeds. Record PSNR, SSIM and LPIPS where validated. Disclose missing metrics. Treat changed precision, sampling, appearance and optimizer state as distinct experiments with their own identities and recovery tests.
6. **Respect existing boundaries.** Assign independent verification and use one guarded GPU queue. Retain admission, thermal, memory, timeout, interaction and replay limits. Keep payloads private. No release, default change, new hardware claim or cross-platform deployment follows from this plan.

The advisory’s §10 targets remain planning goals. Its initial goals include 1.25× training throughput, 20% less time to matched quality, 10% lower peak memory, 15% higher renderer throughput and 15% lower QHD tail latency. Establish fresh baselines first. Larger learned populations, mobile deployment and a native Metal core remain longer-term possibilities subject to separate evidence.

## Evidence by decision

- [Two-scene compaction cost](https://github.com/KingdomDesignsConsulting/splat-apple/blob/1f86db522ceef04538dac6bee2f77304fe7e0c4d/Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration/phase291_320/PHASE373_COMPACTION_COST_RESULTS.md)
- [Projection reuse cost decision](https://github.com/KingdomDesignsConsulting/splat-apple/blob/1f86db522ceef04538dac6bee2f77304fe7e0c4d/Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration/phase291_320/PHASE383_PROJECTION_QUALIFICATION_RESULTS.md)
- [SplatX mechanism and ownership](https://github.com/KingdomDesignsConsulting/splat-apple/blob/1f86db522ceef04538dac6bee2f77304fe7e0c4d/Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration/phase291_320/PHASE401_KITCHEN_SUBGROUP_LIVENESS_CONTRACT.md)
- [Sustained Kitchen subgroup savings](https://github.com/KingdomDesignsConsulting/splat-apple/blob/1f86db522ceef04538dac6bee2f77304fe7e0c4d/Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration/phase291_320/PHASE403_KITCHEN_SUSTAINED_TILES_RESULTS.md)
- [Scene-specific attribution](https://github.com/KingdomDesignsConsulting/splat-apple/blob/1f86db522ceef04538dac6bee2f77304fe7e0c4d/Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration/phase291_320/PHASE417_418_FIXED_PROFILE_RESULTS.md)
- [Two-bank rejection](https://github.com/KingdomDesignsConsulting/splat-apple/blob/1f86db522ceef04538dac6bee2f77304fe7e0c4d/Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration/phase291_320/PHASE422_PAIRED_COST_RESULTS.md)
- [Kitchen timing spread, first seed](https://github.com/KingdomDesignsConsulting/splat-apple/blob/1f86db522ceef04538dac6bee2f77304fe7e0c4d/Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration/phase291_320/PHASE427_KITCHEN_CLOCK_RESULTS.md)
- [Kitchen timing spread, second seed](https://github.com/KingdomDesignsConsulting/splat-apple/blob/1f86db522ceef04538dac6bee2f77304fe7e0c4d/Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration/phase291_320/PHASE428_KITCHEN_CLOCK_RESULTS.md)
- [Room development witnesses](https://github.com/KingdomDesignsConsulting/splat-apple/blob/1f86db522ceef04538dac6bee2f77304fe7e0c4d/Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration/phase291_320/PHASE434_435_ROOM_HOLDOUT_RESULTS.md)
- [Renderer endurance](https://github.com/KingdomDesignsConsulting/splat-apple/blob/1f86db522ceef04538dac6bee2f77304fe7e0c4d/Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration/phase291_320/PHASE437_440_RENDERER_RESULTS.md)
- [Population simulation](https://github.com/KingdomDesignsConsulting/splat-apple/blob/1f86db522ceef04538dac6bee2f77304fe7e0c4d/Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration/phase291_320/PHASE442_445_POPULATION_RESULTS.md)
- [Adjoint timing](https://github.com/KingdomDesignsConsulting/splat-apple/blob/1f86db522ceef04538dac6bee2f77304fe7e0c4d/Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration/phase291_320/PHASE447_SUSTAINED_ADJOINT_RESULTS.md)
- [Adjoint recovery](https://github.com/KingdomDesignsConsulting/splat-apple/blob/1f86db522ceef04538dac6bee2f77304fe7e0c4d/Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration/phase291_320/PHASE448_449_COLD_ADJOINT_RESULTS.md)
- [Memory readback](https://github.com/KingdomDesignsConsulting/splat-apple/blob/1f86db522ceef04538dac6bee2f77304fe7e0c4d/Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration/phase291_320/PHASE450_MEMORY_RESULTS.md)
- [Private viewer qualification](https://github.com/KingdomDesignsConsulting/splat-apple/blob/1f86db522ceef04538dac6bee2f77304fe7e0c4d/Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration/phase291_320/PHASE490_CLOSURE_RESULTS.md)
- [Observer and workflow baseline](https://github.com/KingdomDesignsConsulting/splat-apple/blob/1f86db522ceef04538dac6bee2f77304fe7e0c4d/Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration/phase291_320/PHASE468_475_RESULTS.md)
- [Room reconstruction, replay and export](https://github.com/KingdomDesignsConsulting/splat-apple/blob/1f86db522ceef04538dac6bee2f77304fe7e0c4d/Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration/phase291_320/PHASE475E_G_RESULTS.md)
- [Sorting decision](https://github.com/KingdomDesignsConsulting/splat-apple/blob/1f86db522ceef04538dac6bee2f77304fe7e0c4d/Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration/PHASE153_SORTING_OPTIMIZATION_DECISION.md)
- [Historical dense controls](https://github.com/KingdomDesignsConsulting/splat-apple/blob/1f86db522ceef04538dac6bee2f77304fe7e0c4d/Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration/PHASE190_FINAL_ARCHITECTURAL_QUALIFICATION.md)
- [Resident optimizer study](https://github.com/KingdomDesignsConsulting/splat-apple/blob/1f86db522ceef04538dac6bee2f77304fe7e0c4d/Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration/PHASE198_GPU_RESIDENT_OPTIMIZER_AND_UPDATES.md)
