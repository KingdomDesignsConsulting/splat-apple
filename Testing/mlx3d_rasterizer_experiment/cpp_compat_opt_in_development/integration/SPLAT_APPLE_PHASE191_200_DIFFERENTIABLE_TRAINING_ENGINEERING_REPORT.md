# Splat-Apple Phases 191–200 differentiable training engineering report

## Executive decision

Retain the hybrid differentiable renderer as source-only research for fixed-population, first-order, SH-DC training on the tested Mac mini M4. Keep the qualified Phase 155 forward renderer and the established renderer defaults. Production training is not ready.

The successful audits verified 13 fresh GPU workers with 0 reused. Maximum admitted GPU use was 22% and minimum free memory was 73%. Every admitted worker used two readings at or below 35% at least two seconds apart. Pinned worker dependency SHA-256 is c4ed4b3acba61a083a5a23fbd9388f1ccbdd44579c7b951506393115f4e730fa. Raw worker artifacts contain the exact commands, memory records, parameter identities, and measured timings.

| Objective | Disposition |
|---|---|
| Training architecture and baseline | Audited and measured for existing MLX Python. |
| Gradient contract and CPU reference | Defined and qualified for the fixed-membership first-order scope. |
| Native backward, opacity, RGB, projected geometry and background | Qualified against float64 references. |
| 3D position, scale, rotation and opacity logits | PASS in the tested 3D fixtures. |
| SH | Degree zero, interior of the color clamp. |
| GPU optimizer | Existing device-side Adam selected. Grouped compilation passed a microbenchmark only. |
| Population management | Fixed population. Densification and pruning are outside the current implementation. |
| Experimental integration and checkpoint recovery | Fixed-population training and numerical next-step recovery qualified. |
| Convergence, quality, performance and memory | Short synthetic and downsampled real-image results in Phase 200. |
| Forward regression | Protected Phase 190 source comparison and retained forward qualification. |
| Production training | Not ready. Full-scale convergence, broader coverage and population operations remain open. |
| PR #1 | Draft and unmerged. |

## Individual reports

- [Phase 191 report](PHASE191_TRAINING_ARCHITECTURE_AUDIT.md)
- [Phase 192 report](PHASE192_TRAINING_PERFORMANCE_BASELINES.md)
- [Phase 193 report](PHASE193_DIFFERENTIABLE_RENDERING_MATHEMATICAL_CONTRACT.md)
- [Phase 194 report](PHASE194_GRADIENT_REFERENCE_QUALIFICATION.md)
- [Phase 195 report](PHASE195_NATIVE_BACKWARD_COMPOSITING.md)
- [Phase 196 report](PHASE196_PROJECTED_PARAMETER_GRADIENTS.md)
- [Phase 197 report](PHASE197_3D_GAUSSIAN_PARAMETER_GRADIENTS.md)
- [Phase 198 report](PHASE198_GPU_RESIDENT_OPTIMIZER_AND_UPDATES.md)
- [Phase 199 report](PHASE199_DIFFERENTIABLE_TRAINING_INTEGRATION.md)
- [Phase 200 report](PHASE200_FINAL_TRAINING_QUALIFICATION.md)

## Local assets and reproduction

The research datasets are existing local copies. The original publishers identify the training assets. A local license notice was unavailable for those copies, and the GitHub archive contains aggregate evidence and hashes rather than source images, scene assets or trained models. [NeRF source and Fern example](https://github.com/bmild/nerf) · [Mip-NeRF 360 dataset](https://jonbarron.info/mipnerf360/).

The experiment branch is experiment/m4-phase191-differentiable-training and starts from Phase 190 evidence commit e5426bb7ab38caff4b40f518e70bad8b5538788c. GitHub is authoritative. Google Drive archival remains outstanding under the existing restriction.

~~~sh
B=Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration
PYTHONPATH="$PWD" python tests/test_gradient_reference.py
bash "$B/run_phase191_200.sh" 192 --attest-m4 --out phase192_training_NEW.json
bash "$B/run_phase191_200.sh" 195 --attest-m4 --out phase195_gradients_NEW.json
bash "$B/run_phase191_200.sh" 200 --attest-m4 --out phase200_training_NEW.json
~~~

The executed top-level training calls used the corresponding Python runner under pinned Conda. Worker logs preserve exact arguments and admission history. Use fresh output names and --resume-from for remaining whole workers with the same manifest. Set SPLAT_SCENE_ROOT to the local project parent when reproducing the real-image matrix.

## Next campaign priorities

1. Profile representative native and autodiff steps at larger safe dimensions, then decide whether to remove the remaining tile sizing readbacks or reduce atomic contention.
2. Establish longer convergence and held-out evaluation against broader scene and camera workloads before selecting a default.
3. Add auditable population changes with exact parameter and optimizer-state remapping.
4. Establish gradient and convergence coverage for higher SH degrees. Evaluate memory-efficient recomputation and mixed precision only with fresh numerical baselines.
