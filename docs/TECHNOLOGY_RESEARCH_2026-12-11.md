# Splat-Apple — Technology Research and Optimization Review

**Date:** 2026-12-11  
**Status:** Research advisory; not an implementation authorization or qualification result  
**Scope:** Apple Silicon, Metal, MLX, differentiable Gaussian rasterization, training and rendering

## 1. Executive findings

The objective is to move beyond reliable opt-in Apple Silicon training/rendering toward competitive native performance while preserving qualified paths. Independent native Metal trainers provide especially valuable architecture and correctness references. Prioritize PERF-GS, msplat, SplatX Metal, SprintGS, and HiGS, followed by Faster-GS, FastGS, gsplat upstream improvements, and workload-centric profiling.

External performance figures below are author-reported research leads from the December 11 research conversation, not independently reproduced results. Verify repository revisions, licenses, paper metadata and claims before implementing or citing them as established facts. Do not infer M4 performance from NVIDIA or M4 Max results.

## 2. Historical project baseline

Source: [Phase 290 technical-state transition document](https://github.com/KingdomDesignsConsulting/splat-apple/blob/d5ef8f9c1b0023e4e3df745a4bbf3ea439cac169/docs/architect-transition/02-TECHNICAL-STATE.md).

Historical host: Mac mini M4, 24 GiB unified memory, MLX/MLX-Metal 0.32.4, MLX3D 0.3.0. Selected historical trainer: Phase 260 SH0, original population policy and frozen Phase 230 objective. Phase 155 was the recommended experimental forward renderer.

| Workload | Warm step ms | Tile planner ms | Loss + image VJP ms | Compositor + VJP ms | Projection + VJP ms |
|---|---:|---:|---:|---:|---:|
| Fern 4K | 10.056 | 0.732 | 6.353 | 0.665 | 2.400 |
| Bonsai 4K | 15.596 | 0.971 | 6.137 | 4.942 | 2.427 |
| Dense synthetic 4K | 7.950 | 0.877 | 2.512 | 1.501 | 2.543 |
| Synthetic 25K | 25.550 | 1.283 | 8.336 | 4.297 | 10.914 |

Separately synchronized diagnostics overlap/recompute work; they are not additive. Historical priorities: loss at small scale, projection at larger scale, compositor at high overlap. Refresh profiles against the latest qualified Phase 382+ baseline before selecting work.

Earlier exact culling and hierarchy experiments did not establish end-to-end improvements. Phase 189 stable hierarchy was exact but slower. Cached-target loss saved 4.91–18.51% in four matched dynamic comparisons but sometimes degraded PSNR and altered population decisions. SH1 did not improve final quality in the four historical matched trials. Do not repeat rejected campaigns without materially different evidence.

## 3. Highest-value external projects

### 3.1 PERF-GS — Electronic Arts

[Repository](https://github.com/electronicarts/perf-gs)

November 2026 cross-vendor Python/Slang training architecture, reportedly independent of CUDA and PyTorch. The earlier research identified these reported RTX 4090 mean results across nine Mip-NeRF 360 scenes:

| Preset | Training time | PSNR |
|---|---:|---:|
| Ultrafast | 10.51 s | 27.13 dB |
| Balanced | 15.91 s | 27.40 dB |
| Quality | 22.68 s | 27.90 dB |
| Quality+ | 122.66 s | 28.23 dB |

Balanced reportedly uses approximately 2.81 GiB GPU memory. Apple M2 compatibility via MoltenVK was reported, not comparable M4 timing.

Investigate GPU-native scheduling, fixed-point gradient accumulation, training-image streaming, compact optimizer state, intermediate allocations, quality/budget policies and Slang algorithms as references. Benchmark an isolated M4 installation with matched scenes, resolution, quality and evaluation protocol. Do not replace native Metal with MoltenVK merely to reproduce a competitor.

### 3.2 msplat — Native Metal trainer

[Repository](https://github.com/rayanht/msplat)

Reported native Metal projection, sorting, differentiable rendering, SSIM, optimizer and refinement pipeline. Developer-reported M4 Max figures of roughly 70 seconds training and 350 FPS rendering are not normalized or verified on the base M4.

Audit native projection derivatives, GPU-side optimizer, fused loss, persistent state and synchronization frequency. Investigate MLX as an orchestration/interoperability layer around an independently qualified Metal core, retaining existing compatibility.

### 3.3 SplatX Metal

[Repository](https://github.com/PoSTMEDIA-AI/splatx-metal)

Reported gsplat-derived Metal/C++ trainer with MCMC densification, Brush-derived radix sorting, SPZ and MetalSplatter integration. Review native backward projection, sorter, optimizer, population management and command submission. Use as an independent correctness/performance reference. Verify license and pinned source before reuse.

### 3.4 HiGS

[Research project](https://research.nvidia.com/labs/sil/projects/higs/)

Rendering research from May 2026 and differentiable training research from November 2026 were identified in the original review. Investigate macro-tiles, segmented sorting, balanced batches and fused backward projection/optimizer work. The earlier review reported inference integration in gsplat and training code forthcoming.

Compare explicitly against Phase 189 before revisiting hierarchy. The new hypothesis is improved workload balance and bandwidth reduction, not hierarchy alone.

## 4. Algorithmic training improvements

### 4.1 FastGS

[Project](https://fastgs.github.io/) · [Repository](https://github.com/fastgs/FastGS)

CVPR 2026 Highlight; reported 2–7x improvements across backbones. Investigate multi-view evidence for growth, pruning of unhelpful primitives, adaptive budgets and reconstruction-error-driven refinement. Treat population changes as new strategies, not mathematically equivalent optimizations.

### 4.2 Faster-GS

[Repository](https://github.com/duEuler/3D-FAST-faster-gaussian-splatting)

CVPR 2026; reported approximately 2–5x speedups and memory reductions. Compare projection, loss, gradient reduction and optimizer kernels for transferable Metal algorithms rather than CUDA-specific assumptions.

### 4.3 gsplat development

[Repository](https://github.com/nerfstudio-project/gsplat)

Upstream development leads identified for the 1.6 series (verify PRs and release status):

| Development | Reported date | Relevance |
|---|---|---|
| Tighter ellipse/tile intersection | April 2026 | Conditional |
| Native MCMC noise injection | May 2026 | Population policy |
| Rasterization kernels | June 2026 | High |
| FP16 spherical harmonics | June 2026 | High |
| Sparse active tiles | July 2026 | Sparse workloads |
| Projection kernels | July 2026 | Very high |
| Split diffuse/view-dependent SH | August 2026 | Future SH |
| Fused SH direction/backward | August 2026 | High |

Prioritize projection and backward implementations above wholesale tile-planner rewrites.

### 4.4 SprintGS

[Paper](https://arxiv.org/abs/2611.33796)

Reported November 25, 2026 preprint: scheduled tile culling returning toward exact footprints, removal of nearly transparent converged Gaussians, efficient backward thread communication, fused loss/image gradient without a separate loss map. Reported 2.15x speedup over FastGS and 1.81x in higher-quality configuration. Fused loss is especially relevant to historical Splat-Apple profiles; isolate it before introducing approximate culling or population changes.

## 5. Apple-specific developments

### 5.1 MLX dependency qualification

[Release history](https://github.com/ml-explore/mlx/releases) · [Reported overhead issue #5021](https://github.com/ml-explore/mlx/issues/5021)

MLX 0.32.5 was identified as a November 25, 2026 release. Screen upstream convolution boundary fixes, buffer ownership, custom Metal source/hash caching, sort selection, large-grid reduction overflow, shapeless scan compilation and numerical/gradient fixes. Confirm exactly which release contains each change. Investigate reported per-operation evaluation overhead; do not automatically upgrade protected dependencies. Compare identical workloads in isolated pinned environments.

### 5.2 Metal TensorOps and neural accelerators

[WWDC26: Optimize custom machine learning operations with Metal tensors](https://developer.apple.com/videos/play/wwdc2026/330/)

Explore cooperative tensors, quantized formats and custom SIMD-group mappings for dense covariance/SH operations on compatible future devices. M5/A19 neural acceleration is not available on M4; irregular rasterization is not inherently a dense matmul problem. Keep this exploratory and hardware-gated.

### 5.3 GPU profiling

[GPU occupancy](https://developer.apple.com/documentation/xcode/finding-your-metal-apps-gpu-occupancy) · [Metal performance analysis](https://developer.apple.com/documentation/xcode/analyzing-the-performance-of-your-metal-app)

| Bottleneck | Candidate response |
|---|---|
| Register pressure | Reduce live intermediates |
| Threadgroup memory pressure | Change tile/batch sizes |
| Memory bandwidth | Compact layouts, fuse stages |
| Low occupancy | Tune dispatch geometry |
| Cache thrashing | Improve locality |
| CPU submission delays | Reduce synchronization and dispatches |
| SIMD divergence | Balance work |
| Atomic contention | Local aggregation, hierarchical reductions |

High GPU utilization alone is not evidence of efficient execution.

### 5.4 RealityKit

[GaussianSplatComponent](https://developer.apple.com/documentation/realitykit/gaussiansplatcomponent)

Investigate native viewing, supported formats, sorting and OS/device availability. This is an interoperability option, not a differentiable training replacement.

## 6. Additional research

### 6.1 SSF-GS — Persistent densification signals

[Paper](https://arxiv.org/abs/2611.35382)

Reported November 26, 2026 preprint evaluates persistent signals across observation windows instead of immediate threshold decisions. Reported 17.9–30.6% fewer final Gaussians, 8.5–11.8% lower peak GPU memory, and 6.2–14.3% lower training time relative to vanilla 3DGS. Test against stable IDs and existing population infrastructure; connection to earlier decision divergence is a hypothesis.

### 6.2 Fused differentiable SSIM

[Repository](https://github.com/rahul-goel/fused-ssim)

Review reported Metal support, localized/separable Gaussian convolution and shared image statistics. Compare against existing separable loss, cached-target experiments and SprintGS. Preserve boundary semantics and frozen objective. Do not add PyTorch as a runtime dependency.

### 6.3 Second-order optimization

- [3DGS²-TR](https://arxiv.org/abs/2602.00395): reported approximately 50% fewer iterations than Adam in fixed-population experiments using diagonal curvature/trust-region techniques.
- [Scene-distribution-aware optimization](https://arxiv.org/abs/2611.33698): reported higher PSNR in less than half the time of its sampled second-order baseline using view selection and compositing reuse.

Evaluate wall-clock time to matched quality, not iteration count alone.

### 6.4 Brush

[Repository](https://github.com/ArthurBrussee/brush) · [Releases](https://github.com/ArthurBrussee/brush/releases)

Review backward atomic reductions, bounded MCMC growth, streaming and loading. Maintain as a cross-platform comparison candidate.

### 6.5 glTF and SPZ

[Khronos announcement](https://www.khronos.org/news/press/gltf-gaussian-splatting-press-release)

February 3, 2026 extension release candidate reported in original review. Investigate compact assets, GPU-ready layouts, transmission and interoperable deployment. Verify current extension status and codec compatibility; this is not primarily a training acceleration technique.

### 6.6 Commercial developments

[Laan Labs: Gaussian Splat Training on Apple Silicon with Metal](https://labs.laan.com/blogs/gaussian-splat-training-on-mac-with-metal)

Reported September 30, 2026 article updated October 4. Native Apple training is becoming competitive; differentiation should center on reliability, throughput, integration and quality.

## 7. Proposed research ledger

IDs below are proposed research identifiers, not existing phase numbers. Impact and risk are qualitative and must be re-ranked against current evidence.

| ID | Campaign | Potential impact | Risk |
|---|---|---|---|
| SA-R01 | Fused SSIM, L1 and image VJP | Very high | Medium |
| SA-R02 | Native Metal projection and VJP | Very high | Medium |
| SA-R03 | PERF-GS, msplat, SplatX comparison | Very high | Low |
| SA-R04 | SIMD-group gradient aggregation | High | Medium |
| SA-R05 | GPU hardware-counter profiling | High | Low |
| SA-R06 | Fused backward projection and Adam | Very high | High |
| SA-R07 | HiGS-inspired load balancing | High | High |
| SA-R08 | MLX dependency qualification | Medium | Low |
| SA-R09 | Second-order optimization | Very high | High |
| SA-R10 | M5 neural accelerator backend | Uncertain | High |
| SA-R11 | FastGS/SSF-GS population policies | High | Medium |
| SA-R12 | Mixed-precision scene storage | High | Medium |
| SA-R13 | Sparse active-tile execution | Medium-high | Medium |
| SA-R14 | GPU-resident training state | Very high | High |
| SA-R15 | SPZ, glTF, RealityKit interoperability | Medium | Medium |
| SA-R16 | Bounded training-image streaming | High at scale | Medium |
| SA-R17 | Progressive SH scheduling | High | Medium |
| SA-R18 | Automated kernel configuration search | High | Medium |
| SA-R19 | Redundancy-aware training-view selection | High | Medium |
| SA-R20 | Dense QHD tail-latency reduction | High | High |

## 8. Proposed architecture

```mermaid
flowchart TD
    API[Existing Python / C++ / MLX API] --> MLX[Qualified MLX backend / protected fallback]
    API --> METAL[Experimental opt-in native Metal backend]
    subgraph GPU[Persistent GPU-resident state]
      P[Projection and visibility] --> T[Tile planning and sorting]
      T --> R[Differentiable rasterization]
      R --> L[Fused loss and image gradient]
      L --> B[Gradient reduction and projection VJP]
      B --> O[Optimizer and population management]
    end
    METAL --> P
    O --> E[Checkpoint / evaluation / PLY / SPZ / glTF]
```

Develop incrementally; do not rewrite or replace qualified defaults. Preserve API compatibility, numerical correctness, transaction semantics and recoverability. Native intermediate ownership may reduce materialization, allocation and synchronization.

## 9. Quantifying potential improvements

Amdahl's law: new latency = baseline latency × (1 − f + f/s), where f is the actual non-overlapping fraction optimized and s is its speedup.

For example, if half of a 10.056 ms training step were accelerated 2x, the modeled step becomes 7.542 ms (1.333x throughput). For 6,000 fixed-workload steps this is 60.336 s versus 45.252 s. This is illustrative, not a prediction; excludes initialization, changing population, recovery and evaluation. Do not derive f directly from the separately synchronized Phase 290 diagnostic measurements.

## 10. Proposed performance objectives

Targets, not forecasts; establish a fresh qualified baseline first.

| Metric | Short | Medium | Long |
|---|---|---|---|
| Training throughput | 1.25x | 1.5–2x | 3x+ |
| Time to matched quality | 20% lower | 40% lower | 60%+ lower |
| Peak unified memory | 10% lower | 25% lower | 40% lower |
| Renderer throughput | 15% higher | 30% higher | 2x |
| QHD tail latency | 15% lower | 30% lower | 50% lower |
| Real-scene scale | Expand qualification | Million-Gaussian-class investigation | Hardware-limited |
| Numerical correctness | Preserve tolerances | Preserve tolerances | Preserve tolerances |

## 11. Multi-agent campaign

| Role | Assignment | Deliverable |
|---|---|---|
| Lead architect | Protect baselines, coordinate | Reconciled ledger |
| External researcher | PERF-GS, msplat, SplatX, Faster-GS | Pinned source-level comparison |
| Metal engineer | Projection, reduction, dispatch | Isolated prototypes |
| Mathematical correctness engineer | Loss, gradients, optimizer | Independent reference tests |
| Training algorithm engineer | FastGS, SSF-GS, second-order methods | Controlled quality experiments |
| Performance engineer | Counters, memory, external comparisons | Matched benchmarks |
| Integration/release engineer | MLX, packaging, recovery | Opt-in qualification |

Parallelize source/CPU work; coordinate physical GPU workloads with Triangle Splatting and Flash-iOS. Respect existing admission controls; record thermal and contention data. Do not presume agents have been dispatched by this report.

## 12. Experimental acceptance

[From Splats to Silicon](https://arxiv.org/abs/2609.06157) · [GSPROF](https://github.com/HAPPYPMN/gsprof)

Workload-centric profiling is important: fewer Gaussians, tile associations or bytes do not necessarily yield lower latency.

Record complete synchronized step latency; matched-quality wall time (PSNR, SSIM, LPIPS); total and active Gaussian counts; tile associations; evaluated and blended pixel contributions; GPU traffic and atomics where measurable; median/p95/p99 render latency; peak unified memory; allocation behavior; checkpoint/recovery and continued-training correctness; thermal and competing workloads.

Use matched scene, splits, camera model, initialization, random seeds, resolution, population policy and objective. Separate approximate rendering and changed training objectives from equivalent optimizations. Preserve failed attempts and verify licenses before importing external code.

## 13. Roadmap

**Short term:** refresh current stage profiles; audit msplat Metal kernels, SplatX projection/backward, PERF-GS training and SprintGS/fused-ssim; benchmark external engines on M4 under controlled conditions; implement the best isolated candidate; require numerical parity and end-to-end gains.

**Medium term:** native projection derivatives, lower gradient traffic, fused optimizer and persistent GPU state; investigate population policies and mixed precision with equal-quality evaluation.

**Long term:** scalable Apple-native training/rendering across hardware generations, high-resolution large-population reconstruction, macOS and potential iOS/iPadOS deployment, standard assets, shared-GPU operation and hardware-specialized acceleration.

## 14. Overall assessment and limitations

The five highest-priority investigations are msplat, PERF-GS, SprintGS, SplatX Metal and HiGS. The architectural direction worth exploring is a more comprehensive native Metal core while retaining MLX compatibility and qualified execution paths.

This report transcribes the substantive December 11 research review into Markdown (interactive visuals replaced with tables, formulas and a Mermaid diagram). The historical internal source was retrieved from GitHub. External links and reported figures are retained from the prior review; this documentation commit does not independently revalidate them. No external benchmarks or experiments were run. The research is not yet reconciled against every Phase 291–382+ implementation; inspect current HEAD, qualification evidence, rejected candidates and dependencies before scheduling work. Targets, rankings, architecture and agent assignments are proposals, not adopted project policy.

Consider a recurring technology watch for actionable Gaussian splatting, Metal, MLX and Apple Silicon developments. No recurring task is created by this report.
