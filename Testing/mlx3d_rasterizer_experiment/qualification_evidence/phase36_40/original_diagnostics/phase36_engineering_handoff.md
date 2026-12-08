# Splat-Apple / MLX3D Fast rasterizer: Phase 36 handoff

## Status

The candidate is **unvalidated**. This Codex execution session has no Metal device (`ImportError: [metal::load_device] No Metal device available`), so no Phase 36 images, timing, or quality metrics were generated. No production source was changed and nothing was pushed. The separate test script is `bench_phase36_cpp_radius_clipped.py`.

## Established evidence

The supplied Phase 35 results for camera 72, displaced Bonsai, normalized scene, seed 12345, population max 800,000 show:

| Density | Baseline global alpha RMSE | No-clamp Fast bounds | No-clamp + CPP bounds | CPP target tile IDs | Baseline Fast target tile IDs |
|---:|---:|---:|---:|---:|---:|
| 400K | 0.008096 | 0.265804 | 0.001963 | 38,167 | 137 |
| 700K | 0.050457 | 0.205235 | 0.002092 | 66,773 | 258 |

Unclamped Fast conics match CPP closely (about 5e-7 relative p90 in the sampled CPP target-tile IDs). Replacing only radius/bounds using the previous independent reconstruction did not recover global parity. The `detinv=aa*cc-bb*bb` RuntimeWarning comes from the *diagnostic Python reconstruction* operating on nonfinite/ill-conditioned inverse covariance; it does not establish a Metal kernel failure.

The native CPP path (`mlx_gs/csrc/rasterizer.metal`, `geometry_forward`) uses the unbounded Jacobian, computes `ceil(3*sqrt(lambda1))`, and caps the radius at 1,000 pixels for valid z. Its tile builder (`mlx_gs/renderer/rasterizer_metal.py`, `get_tile_interactions`) clamps each lower and upper tile coordinate to the grid **before** calculating interaction counts, with no whole-footprint offscreen rejection. Fast (`mlx3d/splatting/fast.py`, `_GEOMETRY_SRC`) clamps the Jacobian to a padded frustum, leaves radius uncapped, and rejects footprints wholly outside the image before tile expansion. These are distinct policies; CPP's large border list can include fully offscreen circles. That is a concrete over-inclusion in CPP's list. Whether those particular circles contribute at pixels has not been measured; the CPP radius cap and finite precision complicate that assessment. CPP parity alone is therefore insufficient to label all added coverage correct.

Earlier Phase 27 CPU replay of a high-error border pixel at (13, 518) matched CPP alpha approximately 0.99617 versus Fast approximately 0.40673. This supports the claim that *some* missed entries affect the rendered alpha; it does not show that all 38K/67K CPP entries are necessary. Prior Phase 32 sampled CPP-only IDs have very large offscreen projected centers and large covariance eigenvalues, which is consistent with the border-list mechanism.

## Phase 36 hypothesis and experiment

The script compares four variants at fixed density and camera:

1. Baseline Fast.
2. Unclamped Fast Jacobian with ordinary Fast bounds.
3. Unclamped Fast Jacobian and Fast centers/conics, but CPP's stage-1 radius and CPP's clipped-edge tile-bound semantics. This isolates radius plus edge semantics without reading the CPP interaction list.
4. Unclamped Fast Jacobian with the exact CPP interaction rectangles as a parity control.

The script saves a separate JSON result. It uses in-memory renderer hooks and does not edit installed MLX3D or splat-apple code. Run one density per process and enforce a 120-second wall-time limit externally. The input path and camera options match Phase 35. Example from the splat-apple repository root:

```bash
PYTHONPATH="$PWD/Testing/mlx3d_rasterizer_experiment:$PWD" conda run -n gs-mps python /path/to/bench_phase36_cpp_radius_clipped.py \
  --ply results/bonsai_mlx_cpp_20261008_200230/ply/bonsai_final.ply \
  --img-folder images_4 --camera 72 --counts 400000 --population-max 800000 \
  --normalized-scene --displacement 2 --target-tile-x 0 --target-tile-y 32 \
  --seed 12345 --offset 0.5 \
  --output-dir Testing/mlx3d_rasterizer_experiment/bonsai_phase36_cpp_radius_clipped_400k
```

Repeat with `--counts 700000` and a distinct output directory. Stop either process after two minutes. Do not overwrite the Phase 35 `results.json`.

## Decision rule and next experiments

If variant 3 approaches variant 4 in both tile and global RMSE, independently reproduce CPP radius in the Fast Metal geometry kernel: remove Jacobian clamp, cap valid radius at 1,000 pixels, and test clipped-edge bounds. Before accepting that as a fix, add a targeted ablation that omits fully offscreen circles and checks whether CPP image pixels change. If omission does not alter pixels, avoid the extra interactions in the production proposal. If omission alters pixels, inspect those Gaussians' actual inverse-conic power and alpha at the affected pixels; determine whether the 3-sigma bounding rule or covariance precision is wrong.

If variant 3 still has a large global regression, compare per-Gaussian Fast and CPP radii, centers, valid masks, and tile rectangles for the largest error pixels. Inspect NaN/Inf, determinant cancellation, and camera-behind cases before changing the Metal kernel. The current Phase 35 script's inverse-conic radius reconstruction should mask nonfinite coefficients *before* arithmetic and use the same radius cap/validity logic as the production path. It should never be treated as a parity oracle without that correction.

A production change requires evidence from actual image crops and whole-image alpha RMSE, PSNR, SSIM (where applicable), render time, total and per-tile interaction counts, and camera 72 plus at least one other camera. Test 400K, 700K, a trained scene, and a 1.6M scene, while splitting runs so none waits more than about two minutes. Compare against both CPP and observed pixel contribution, then review the proposed minimal Metal diff before modifying production. No such regression results are available from this session.

## Source and reproducibility notes

- Phase 35 input: `Testing/mlx3d_rasterizer_experiment/bonsai_clamp_policy_sweep/results.json` and `bench_bonsai_cpp_free_bounds.py`.
- CPP projection: `mlx_gs/csrc/rasterizer.metal`, `geometry_forward`.
- CPP tile expansion: `mlx_gs/renderer/rasterizer_metal.py`, `get_tile_interactions`.
- Fast geometry: installed `mlx3d/splatting/fast.py`, `_GEOMETRY_SRC`.
- Phase 36 test: `bench_phase36_cpp_radius_clipped.py`, based on the Phase 35 script with a distinct variant and output directory.
