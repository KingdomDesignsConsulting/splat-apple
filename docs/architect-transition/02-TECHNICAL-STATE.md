# 02 — Technical state at the Phase 290 boundary

Snapshot: 2026-12-08. The exact references below are the starting points for the successor, not promises that the current working checkout is still unchanged. Verify HEAD, dirty state, dependency inventory and available local assets before execution.

## Repository and protected references

| Role | Exact commit | Disposition |
|---|---|---|
| Main after organizational cleanup | `706efec3c5b2c4428eaeae76227b32654063ac13` | Public project and documentation; no experimental default promotion |
| Original forward release | `006330276a6e6737cea22f7bdd2ce5e21c2286e8` | Conditionally ready for measured M4 forward scope |
| Phase 155 forward | `c9e7c1aaa024260b423a4203ffbaf91d90d3294d` | Recommended experimental M4 forward renderer |
| Phase 200 differentiable training | `a1ad058ba912056b1f15414ac1243494d71dd356` | Small fixed-population first-order SH0 research |
| Phase 230 frozen training core | `2aed0f9d5977ec06f3000fa606b9ffd6970b0906` | Fixed-population SH0, frozen objective |
| Phase 230 evidence | `543c2c1698e558f93693e7033cae28abcce5ee32` | Consolidated qualification |
| Phase 260 practical training source | `4012b42e9bd541912d6ee9121d61cfae355e563e` | **Selected research trainer**, original population policy and frozen Phase 230 objective |
| Phase 260 full snapshot | `a287d22c1422a2fa75a2fa5c471cc3a33c0cbf11` | Includes separate cached-target experiment; not proof of integrated cache |
| Phase 290 full snapshot | `80469383977d19bc74df7b78003d5953726f88b9` | Latest research and qualification evidence; optional SH1/cache investigations not selected |
| Recovered archive | `8241b9e3bf793e81186448f9014dca589cf08acb` | Partial Phases 36–40 evidence; Phases 1–35 not recovered |

[PR #1](https://github.com/KingdomDesignsConsulting/splat-apple/pull/1) is draft and unmerged. [PR #6](https://github.com/KingdomDesignsConsulting/splat-apple/pull/6) is draft, head `experiment/m4-phase261-integrated-dynamic-training`, based on `experiment/m4-phase231-practical-training`. Neither is a production release. Keep both protected pending review.

Protected forward SHA-256 identities:

- Phase 155 native runtime: `313ce51b43a0eb41bc50e4931d8ba1b7ce517f1372f3fea9b526c26e9f8bd7dd`
- Host adapter: `2554ff81b3ae12a40a1b7cc07b6cb79769dc0c4036216cf3bf6e8e91ada6425e`
- Fast source: `56a2b0351f05eede765098267e2f9e114f40916136bcdd71a5fd4bbb91e31710`

Confirm file locations from the original qualification manifests rather than assuming every checkout has the same layout.

## Host and execution environment

Previously qualified Mac mini M4 (Mac16,10), 24 GiB unified memory, macOS 26.7.3, Python 3.13.15, MLX and MLX-Metal 0.32.4, MLX3D 0.3.0, NumPy 2.4.2, Pillow 13.0.0, tqdm 4.70.1. Caller Conda environment is `splat_apple`. These are historical pins, not a current host attestation. Preserve isolated dependencies and check exact wheel hashes. Use portable `SPLAT_CONDA_EXE`, `CONDA_EXE`, `SPLAT_CONDA_ENV` and `SPLAT_SCENE_ROOT` conventions.

Primary source is in `mlx_gs/training/`; inspect the exact practical session and checkpoint implementation. Earlier training entry point is `mlx_gs.training.training_session.Session`. Do not assume that the new API is identical. Primary evidence directory is `Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration/`.

The owner reported the active checkout clean after Phase 290. Reverify; start the next experiment from the full Phase 290 evidence snapshot for tooling, explicitly using the selected Phase 260 trainer and objective as controls. Do not automatically select the optional experimental runtime. Leave the preserved original checkout and historical worktrees alone.

## Forward campaign disposition

Phase 155 integrates host camera validation, narrow Full HD scatter512 dispatch and transaction-safe reserve reset. Dense QHD predecessor-sensitive degradation remains unresolved. Rank8, active sizing, exact culling, approximate LOD, hierarchy integration and capacity preflight were rejected or retained as separate research, not default changes. Phase 182 avoided a costly native retry but Phase 183 measured +1.98 s cumulative synchronized rendering by frame 100 versus Phase 155; Phase 186 avoided none of the 19 reconstructed-scene retries. Phase 189 stable hierarchy was exact but slower end to end. Do not repeat those campaigns without materially different evidence.

## Training evolution and accepted scope

Phase 200 qualified first-order native compositing VJP with MLX projection derivatives and SH0, independent float64 reference tests and tiny fixed-population recovery. Phase 230 qualified bounded actual-count tile planning and separable loss, with 50K/512x512 ten-step synthetic execution but checkpoint schema limited to 8,192. Phase 260 introduced stable IDs and lineage, bounded repeated cloning/splitting/pruning, exact survivor moments, zero child moments, transactional remapping and v2 checkpoint recovery. Private wheel smoke passed on the tested M4. The selected policy remains the original 120-step interval, 128 growth budget and 6,144 point cap for the 4,096-start real-scene development fixtures; scale fixtures use their separately specified budgets.

The Phase 237 cached-target loss experiment saved 14.0% Fern and 10.5% Bonsai elapsed time in matched fixed-population runs, with approximately 8 MiB extra peak allocation. It was separate from the selected dynamic trainer and private wheel.

## Phase 290: what the evidence actually shows

### Cache integration

Four matched dynamic comparisons used 4,096 initial Gaussians, 256x192, 15 training views, five development views, 600 steps.

| Block | Elapsed change cached vs frozen | Final PSNR change | SSIM change |
|---|---:|---:|---:|
| Bonsai 0 | -7.21% | -0.8593 dB | -0.009557 |
| Bonsai 1 | -4.91% | -0.4468 dB | -0.013946 |
| Fern 0 | -18.51% | +0.3258 dB | +0.003757 |
| Fern 1 | -8.66% | -0.1516 dB | +0.001944 |

Independent loss/VJP, cache invalidation, transaction and recovery checks passed. Population edit IDs diverged at step 120 in both diagnostic Bonsai blocks. This supports a policy-sensitivity hypothesis, not a proven single threshold cause or mathematical cache defect. Keep cache experimental.

### SH1

Scoped independent reference errors: RGB 5.7e-8, view-dependent position gradient 3.15e-9, coefficient VJP 1.29e-8. Zero higher bands reproduced SH0 RGB bitwise; SH1 checkpoint prototype passed. All four matched 600-step trials finished with lower PSNR and SSIM than SH0. Bonsai reached the 12.938 dB intermediate threshold at step 180 (3.130/2.675 s) vs SH0 step 300 (5.182/4.484 s). Final and sampled equal-time quality favored SH0. SH2/SH3 and progressive degree scheduling remain deferred.

SH0 final development scores: Fern 23.193–23.497 dB, SSIM 0.79885–0.80223; Bonsai 13.010–13.569 dB, SSIM 0.36595–0.36773. These are reduced-resolution development views, not leakage-free final held-out evidence. Existing Gaussian COLMAP maps include observations outside the training subset; the prior Fern replay used a centered-pinhole approximation for SIMPLE_RADIAL images. Do not interpret a performance comparison as a generalized quality claim.

### Scale and recovery

- Two 50,000-start synthetic runs at 512x512, 160 steps each, up to 50,122 Gaussians; approximately 191,000 sampled end-view interactions, approximately 318 MiB peak MLX. Four exact stored-state restores and bitwise next RGB.
- Two 25,000-start synthetic runs at 256x256, 840 steps each, up to 25,658; 42 population-edit events total, six exact stored-state restores; approximately 88,000 sampled end-view interactions and 111 MiB peak MLX.
- Largest real-scene training in this campaign was 4,096 start, up to 4,410, 256x192, 600 steps. Do not conflate synthetic scale, checkpoint storage, recoverable execution and useful reconstruction.
- A Phase 287 initial Bonsai SH0 attempt exceeded the unchanged quaternion continuation tolerance on two components, maximum violating difference 3.4394e-5. Fresh retry passed; original failure remains recorded. Investigate the mechanism, do not redefine tolerance or claim exact long-trajectory determinism.
- 47 fresh verified slots plus six resumed receipts from the same campaign = 53 distinct successful workers; two additional failed attempts (harness unpacking and quaternion tolerance) retained. Maximum admitted GPU 26%, minimum free memory 67%. Private SH0 wheel passed fresh isolated population-edit, checkpoint and rollback smoke. Application import/deployment unqualified.

### Diagnostic performance

| Workload | Complete warm step ms | Tile planner ms | Loss + image VJP ms | Compositor + VJP ms | Projection + VJP ms |
|---|---:|---:|---:|---:|---:|
| Fern 4K | 10.056 | 0.732 | 6.353 | 0.665 | 2.400 |
| Bonsai 4K | 15.596 | 0.971 | 6.137 | 4.942 | 2.427 |
| Dense synthetic 4K | 7.950 | 0.877 | 2.512 | 1.501 | 2.543 |
| Synthetic 25K | 25.550 | 1.283 | 8.336 | 4.297 | 10.914 |

Diagnostics are separately synchronized, overlap/recompute work, and cannot be summed. Prioritize projection at scale, loss at small scenes, compositor at dense overlap; tile rewrite is not currently justified.

## Separate Triangle Splatting study

Do not confuse the approved 276,454-triangle mesh with Gaussian count or treat its latency as a Gaussian baseline. The Phase 231 audit verified 255 training images, 937,260 observations with zero reserved observations, 3,000 sampler iterations excluding all 37 reserved views, 12 fixed training diagnostic views, and byte-exact recovery of a pre-prune checkpoint. Reserved views are localized using their pixels against training landmarks, so the protocol measures interpolation within an acquisition, not independent-acquisition generalization. Reported reserved PSNR 25.67 dB, SSIM 0.8299, LPIPS 0.2627. No matched production comparison exists; preserve production model.

## Source-bound reading list

- [Phase 190 final forward decision](https://github.com/KingdomDesignsConsulting/splat-apple/blob/e5426bb7ab38caff4b40f518e70bad8b5538788c/Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration/PHASE190_FINAL_ARCHITECTURAL_QUALIFICATION.md)
- [Phase 260 final qualification](https://github.com/KingdomDesignsConsulting/splat-apple/blob/a287d22c1422a2fa75a2fa5c471cc3a33c0cbf11/Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration/PHASE260_FINAL_PRACTICAL_TRAINING_QUALIFICATION.md)
- [Phase 231 provenance](https://github.com/KingdomDesignsConsulting/splat-apple/blob/a287d22c1422a2fa75a2fa5c471cc3a33c0cbf11/Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration/PHASE231_EVALUATION_PROVENANCE_AND_RECOVERY.md)
- [Phase 290 final qualification](https://github.com/KingdomDesignsConsulting/splat-apple/blob/80469383977d19bc74df7b78003d5953726f88b9/Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration/PHASE290_FINAL_ADAPTIVE_TRAINING_QUALIFICATION.md)
- [Phase 262 cache comparison](https://github.com/KingdomDesignsConsulting/splat-apple/blob/80469383977d19bc74df7b78003d5953726f88b9/Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration/PHASE262_DYNAMIC_TARGET_CACHE_INTEGRATION.md)
- [Phase 264 stage profile](https://github.com/KingdomDesignsConsulting/splat-apple/blob/80469383977d19bc74df7b78003d5953726f88b9/Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration/PHASE264_DYNAMIC_TRAINING_PROFILE_AND_BASELINE.md)
- [Phase 267 decision divergence](https://github.com/KingdomDesignsConsulting/splat-apple/blob/80469383977d19bc74df7b78003d5953726f88b9/Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration/PHASE267_CACHE_POPULATION_ATTRIBUTION.md)
- [Phase 287 real-scene results and failure](https://github.com/KingdomDesignsConsulting/splat-apple/blob/80469383977d19bc74df7b78003d5953726f88b9/Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration/PHASE287_REAL_SCENE_RECONSTRUCTION_AND_TIME_TO_QUALITY.md)
- [Phase 261–290 reproduction guide](https://github.com/KingdomDesignsConsulting/splat-apple/blob/80469383977d19bc74df7b78003d5953726f88b9/Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration/PHASE261_290_TRAINING_QUALIFICATION_GUIDE.md)

Use the public qualification index for earlier reports. The previous architect reviewed the committed reports, not all raw worker bytes or all PR #6 source patches. Local assets, worktree state and backup verification must be checked by the local successor.
