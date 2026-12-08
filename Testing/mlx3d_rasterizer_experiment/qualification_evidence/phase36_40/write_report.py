"""Write the engineering decision from recorded experiment artifacts."""
from pathlib import Path
import hashlib
import json

root=Path(__file__).resolve().parent;dest=root/'deliverables'
summary=json.loads((dest/'summary.json').read_text())
accuracy='\n'.join(f"| {r['camera']} | {r['n']:,} | {r['global_rmse']:.8f} | {r['tile_rmse']:.8f} | {r['alpha_psnr_db']:.2f} | {r['alpha_ssim']:.8f} |" for r in summary['accuracy_control'])
matrix=(dest/'quality_matrix.md').read_text()
ply=Path('results/bonsai_mlx_cpp_20261008_200230/ply/bonsai_final.ply')
plyhash=hashlib.sha256(ply.read_bytes()).hexdigest()
report=f'''# Splat-Apple / MLX3D Fast: geometry, coverage, and CPP compatibility

2026-10-20 · Apple M4, 24 GB · Phases 36–40 · test-only investigation

## Decision

A production-independent Metal candidate now reproduces CPP alpha closely at both required densities and both tested views. At `t_min=0.0001`, whole-image alpha RMSE is **0.00007187 / 0.00009528** for camera 72 at 400K / 700K, and **0.00006807 / 0.00006873** for camera 0. At the original Fast `t_min=1/255`, errors are about 0.002, matching the earlier CPP-bounds injection control.

The candidate is validated as **CPP compatibility**, not as a universally more correct projection. CPP has two interacting coverage artifacts: its 1,000-pixel radius cap omits legitimate support of its own projected ellipses, and clamping fully offscreen bounds into border tiles accidentally restores some of those ellipses only at image edges. A further check against original 3D Gaussian ray support shows that the dominant huge ellipses themselves can be projection artifacts. Shipping an unconditional CPP-matching default is therefore not recommended.

The smallest proposed patch removes the padded-frustum Jacobian clamp, caps the radius at 1,000 pixels, retains clipped edge rectangles, and uses a safe denominator for rejected near/behind-camera Gaussians. The preferred compatibility candidate additionally rejects offscreen rectangles whose ellipse cannot reach a qualifying pixel. That optimization preserved **bitwise-identical alpha and RGB images in all 14 regression cases**, while avoiding the enormous irrelevant border lists. No production source, installed package, commit, or GitHub push was changed.

## Diagnostic corrections that changed the investigation

`_render_stage1` returns `(centers, covariance, radii, valid_mask, depths, colors)`. Phase 35 read `stage[3]` as the radius, so its “CPP radius + Fast centers” tests used Boolean 0/1-pixel radii. The same mistake affected Phase 32 radius statistics. Several component tests also read `stage[2]` as depth, invalidating historical rows that injected that value as depth. Historical images/metrics that used the actual native CPP list, correct covariance, or no depth injection remain useful.

Six diagnostic scripts were backed up before repair; originals, unified diffs, and before/after hashes are in `../original_diagnostics/`. `bench_bonsai_cpp_free_bounds.py`, `bench_phase36_cpp_radius_clipped.py`, `bench_bonsai_projection_pipeline_audit.py`, `bench_bonsai_geometry_component_matrix.py`, `bench_bonsai_clamp_policy_sweep_v2.py`, and `bench_bonsai_clamp_coverage_factorial.py` now read the correct stages. Nonfinite conic coefficients are masked **before** inverse-determinant arithmetic, fixing the reported `invalid value encountered in subtract` warning. Repaired Phase 35 and Phase 32 were rerun at 400K and 700K with RuntimeWarnings treated as errors; both passed. Existing historical result files were preserved.

With the real radius, Fast centers plus CPP clipped-bound semantics reached RMSE 0.001964 / 0.002094 without copying the native CPP interaction rectangles. The earlier conclusion that CPP radius replacement fundamentally failed was based on the diagnostic bug.

## Root-cause experiment

The independent Metal factorial changed one geometry policy at a time. Every row uses the same exp-alpha compositor, principal-point offset +0.5, antialiasing disabled, and original `t_min=1/255`.

| Geometry policy | 400K global alpha RMSE | 700K global alpha RMSE |
|---|---:|---:|
| Fast baseline | 0.008096 | 0.050457 |
| Unclamped Jacobian | 0.265804 | 0.205235 |
| Unclamped + radius cap only | 0.008046 | 0.006201 |
| Unclamped + clipped edges only | 0.265804 | 0.205235 |
| Unclamped + radius cap + clipped edges | 0.001964 | 0.002094 |

The Jacobian clamp explains the covariance difference. The missing cap explains the large global regression after removing the clamp. The offscreen-rejection difference explains the border-tile discrepancy. Both must be considered together to reproduce CPP. The safe-denominator change removes 626 / 1,074 nonfinite conics in rejected Gaussians, with no change in the compatibility images. Camera-behind Gaussians were not the source of the rendered discrepancy; unsafe projection arithmetic on those rejected Gaussians contaminated diagnostics.

The CPP “native tile list” is built in `mlx_gs/renderer/rasterizer_metal.py:get_tile_interactions`, then expanded with the selected MLX Metal fill kernel and sorted with u32 radix keys. It is not a hidden alternative CPP coverage algorithm. Projection/radius are supplied by `mlx_gs/csrc/rasterizer.metal:geometry_forward`; CPP rasterization consumes the resulting list. The native stage caps `ceil(3*sqrt(lambda_max))` at 1,000, and the Python tile builder clips each endpoint before counting, without rejecting wholly offscreen footprints.

### What the 38K / 67K contributors mean

At camera 72, tile (0,32) is the bottom-left 16×8-pixel tile of the 780×520 image.

| Density | Native CPP IDs | Fully offscreen capped circles in that list | IDs qualifying at any tile pixel, independent float64 EWA | Offscreen capped circles that still qualify |
|---:|---:|---:|---:|---:|
| 400K | 38,167 | 38,033 | 107 | 20 |
| 700K | 66,773 | 66,518 | 200 | 37 |

Most entries are edge-clamping over-inclusion. The small contributing subset is important to numerical parity. At pixel (13,518), CPP alpha is 0.996168; removing the capped offscreen entries while keeping the native covariance and compositor drops it to 0.408026. Thus deleting all offscreen entries is not a parity-preserving fix.

CPP's cap is also not conservative for its own EWA model. At 400K, 1,719 valid Gaussians hit the cap; the maximum uncapped radius is 1,678,598 pixels. A float64 reference independently reconstructs quaternion/scale covariance factors, camera projection, and inverse conics from the original Gaussian parameters, then evaluates all valid Gaussians at selected pixels without tile truncation. At (691,0), that reference gives alpha 0.997535, while CPP gives 0.337073. Native CPP rendering with uncapped, alpha-threshold-based support gives 0.997534. This agreement separates coverage loss from list-order or projection-rounding explanations.

However, satisfying the unbounded 2D EWA model is not sufficient evidence of correct 3D support. For Gaussian 201306, camera mean is approximately (-3.3968, 0.7572, 0.02909), with world sigma axes (0.02145, 0.05955, 0.08708). It creates EWA alpha 0.5829 at pixel (0,0), despite a minimum squared Mahalanobis distance of 22,884 along the original forward 3D camera ray. The peak 3D density is effectively zero. All 40 / 48 sampled pixel–Gaussian pairs with EWA alpha >0.1 had squared ray distances above 10,047 / 11,066 at 400K / 700K. This is strong evidence that the dominant near-plane, far-offscreen ellipses are projection artifacts. The ray diagnostic measures peak Gaussian density, not calibrated integrated volumetric alpha; it supports non-intersection, not a complete physically based rendering reference.

Consequently, the CPP border list is neither an intentional exact geometric support set nor a generally reliable correctness oracle. Its radius cap may be a deliberate performance tradeoff, but its edge-clamping behavior produces inconsistent truncation of the same huge ellipse between border and interior pixels. Fast's frustum clamp has a practical purpose in these configurations. Removing it globally needs an explicit rendering-policy decision.

## Candidate artifacts and finite precision

`cpp_compat_minimal.patch` contains the four geometry changes, without pruning. `cpp_compat_pruned.patch` adds a conservative ellipse-versus-clipped-pixel-rectangle check only for capped circles that appear wholly offscreen. It minimizes the conic quadratic on rectangle edges, compares that minimum with an opacity-derived cutoff, and keeps a 0.01 quadratic-value tolerance. Nonfinite decisions retain coverage rather than discard it. The shared cutoff is conservative for the exp-alpha model used by this investigation.

The optimized target list is **157 / 294 IDs**, compared with the unpruned candidate's 38,186 / 66,813. It retains all measured image contributions while producing nearly baseline total interaction counts. The small native-list differences from 38,167 / 66,773 arise from independent Fast projection/radius arithmetic and half-pixel tile-bound conventions; measured conic relative p90 stays around 5e-7 on camera 72 and around 1.4e-6 on camera 0. No CPP geometry is injected into the final candidates.

Fourteen stored float32 alpha/RGB pairs were compared directly: pruned versus unpruned maximum absolute difference was **0.0 for both channels in every case**. This validates pruning for the tested populations and views; its fp32 tolerance is not a proof over every possible ill-conditioned input. A production implementation should retain conservative handling when conic conditioning makes the pruning decision uncertain.

`ewa_support_alternative.patch` provides uncapped, alpha-threshold-derived support as a diagnostic alternative. It closely matches the full projected EWA reference at inspected pixels, but makes these views almost entirely opaque. It is not recommended as a default fix because the original 3D ray check exposes the underlying projection artifact.

These diffs target the exact installed MLX3D source hash recorded in `installed_fast_sha256.txt`; they have **not been applied**. They express the shader candidates directly. Introducing an opt-in production renderer policy and preserving the established default requires a separate reviewed implementation.

## Quality and regression evidence

The original Fast termination threshold leaves most of the approximately 0.002 alpha residual. Using CPP's 0.0001 threshold reduces it substantially:

| View | N | Global alpha RMSE | Tile alpha RMSE | Alpha PSNR dB | Alpha SSIM |
|---:|---:|---:|---:|---:|---:|
{accuracy}

Some residual is expected from differences in termination handling, fp32 projection/inverse arithmetic, and tile conventions. The accuracy threshold is an existing renderer option; it is separate from the geometry patch.

The following 14-case matrix uses the original `t_min=1/255`. Trained means the exact 206,613-Gaussian PLY, normal means density replication with displacement disabled, and displaced means the fixed Phase-25 population RNG with displacement 2. The 400K/700K populations use max 800K; the 1.6M cases use max 1.6M and their own corresponding fixed displacement sequence.

{matrix}

Performance was measured again with 20 randomized paired rounds per case after four warmup frames per path. Both baseline and candidate used the same exp-alpha shader and `t_min=1/255`. Median paired candidate/baseline ratios were **0.979–1.023** across all 14 cases. Absolute median times varied with scene and GPU scheduling, so the raw sequential timing outliers are retained but are not used as the regression conclusion. The paired samples and ordering are in `../020_paired_performance/results.json`. The high-accuracy threshold has its own recorded timing samples; the paired ratios above do not claim to measure its incremental cost.

All reported RGB comparisons use the PLY's SH DC colors, matching the experiment model. The reference RGB is dark, so high RGB PSNR alone would be weak correctness evidence. Alpha images, full-image errors, direct ray checks, and interaction counts are the principal evidence here. Synthetic displacement has no corresponding photographed ground-truth image, and no photometric-ground-truth quality claim is made.

The alpha comparison sheets and enlarged target tile were visually inspected. They show the CPP-compatible candidate retaining the reference image, the baseline border/global differences, and the severe opacity increase from uncapped projection. Per-case unmodified RGB images are stored alongside each result.

## Production proposal

1. Add an explicit CPP-compatibility geometry policy in MLX3D, using the pruned candidate when matching existing splat-apple CPP output is required. Keep the existing frustum-clamped policy as the established default until the near-plane projection policy is resolved. Use the minimal patch as the simpler implementation reference and the pruned patch to preserve performance.
2. Keep exp-alpha behavior explicit. Every experiment baseline and candidate here shares the existing runtime exp-alpha adjustment from the prior investigation; vanilla MLX3D's opacity-times-Gaussian compositor is a different alpha model. A geometry-only production change cannot silently promise full CPP parity with that different compositor.
3. Expose/document the existing `t_min=0.0001` accuracy setting for near-CPP alpha. Preserve the distinction between the shader geometry change and this accuracy/performance option.
4. File a separate CPP geometry/coverage issue: the fixed radius cap and clamped edge rectangles are inconsistent with conservative projected support, while unbounded Jacobian projection is itself unsuitable for some near-plane offscreen Gaussians. A robust solution needs near-plane/frustum-aware projection or clipping, validated against 3D support, rather than simply deleting the cap in both renderers.

No merge or deployment is proposed as an automatic next step. The required engineering result is a tested, reviewable compatibility candidate plus evidence explaining why it should be opt-in. A broader physically based projection redesign remains a separate task.

## Reproduce and inspect

All {summary['bounded_run_count']} bounded experimental runs succeeded; longest wall time was {summary['longest_run_seconds']:.2f} seconds. Each runner imposed a 115-second hard process-group deadline. No experiment waited longer than the user's two-minute limit. Logs contain exact command arrays, working directory, UTC start time, duration, exit status, and stdout/stderr. Later jobs also snapshot their executed source; experiment results contain source hashes and emitted Metal source for reproducibility.

The initial Metal failure was sandbox-specific. The authorized command runner outside the sandbox detected Apple M4 and completed the experiments. Terminal.app access through the computer-control tool was blocked; commands/results were therefore recorded as files under this test folder instead of that Terminal window.

PLY: `{ply}`

PLY SHA-256: `{plyhash}`

Example from the splat-apple repository root, after activating `gs-mps`:

```bash
export PYTHONPATH="$PWD/Testing/mlx3d_rasterizer_experiment:$PWD"
python Testing/mlx3d_rasterizer_experiment/phase36_autonomous_20261020/run_bounded.py \\
  --log-dir Testing/mlx3d_rasterizer_experiment/phase36_autonomous_20261020/new_run_log \\
  --limit 115 -- python -u \\
  Testing/mlx3d_rasterizer_experiment/phase36_autonomous_20261020/bench_phase37_geometry_policy.py \\
  --ply results/bonsai_mlx_cpp_20261008_200230/ply/bonsai_final.ply \\
  --counts 400000,700000 --population-max 800000 --normalized-scene \\
  --displacement 2 --camera 72 --seed 12345 --offset 0.5 --color \\
  --variants baseline,no_clamp_cap_edges_pruned_safe_z --t-min 0.0001 \\
  --output-dir Testing/mlx3d_rasterizer_experiment/phase36_autonomous_20261020/new_results
```

Use fresh log and result directories. The final benchmark refuses to overwrite an existing result directory. Phase 38 tests CPP coverage against the independent float64 projection; Phase 39 supplies paired performance; Phase 40 checks original 3D ray support. `summary.json`, `quality_and_performance.csv`, and `quality_matrix.md` provide inspectable numbers. Proposed patches, source hashes, full-resolution images, floating-point render arrays, corrected diagnostic backups, and all command logs are included in the same folder.
'''
(dest/'ENGINEERING_REPORT.md').write_text(report)
print('Wrote',dest/'ENGINEERING_REPORT.md')
