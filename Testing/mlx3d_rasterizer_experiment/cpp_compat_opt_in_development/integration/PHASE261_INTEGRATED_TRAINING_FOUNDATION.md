# Phase 261 integrated training foundation

The active checkout started clean at a287d22c1422a2fa75a2fa5c471cc3a33c0cbf11. The Phase 155 runtime, host adapter and Fast checksums matched the qualification records. The Phase 230 adaptive session, bounded tile planner and separable objective retained their pinned identities. The frozen PracticalSession remains the Phase 260 baseline. The runner executed on macOS 26.7.3 arm64. The local wheel and private Phase 257 and 258 checkpoints remain in the separate Phase 231 output area.

The caller uses splat_apple, Python 3.13.15, MLX and MLX-Metal 0.32.4, MLX3D 0.3.0 and NumPy 2.4.2. Caller Pillow and tqdm were 12.1.1 and 4.67.3. The isolated workers installed and verified Pillow 13.0.0 and tqdm 4.70.1 from the pinned wheel cache. The caller environment remains intact.

The harness supports four fixed/dynamic and frozen/cached cells, seeded scene blocks, explicit execution order, dimensions, SH0, population policies and caps, evaluation cadence, and checkpoint cadence. It retains the 48 MiB target cache, 6 GiB MLX allocator cache, 13 GiB observed ceiling, two million actual interactions, two 35% GPU checks and 20% free-memory admission. Thermal and memory checks continue during training. The COLMAP fixture identity resolved 20 usable views each for Fern and Bonsai. It generated two complete blocks per scene.

Four independent synthetic workers passed on 128 initial Gaussians at 48×36 for eight steps. Both dynamic cells completed two edit events. The trial used matched inputs, initial RGB and sampling. Three CPU checkpoint tests and 15 CPU qualification-infrastructure tests passed. The standalone CPU population test stopped during MLX import in the restricted shell. Physical workers initialized Metal under the inherited lease.

The first integration extends the existing isolate-only objective binding. Each worker has a separate cache and retains immutable target tensors. Camera indexes do not act as cache keys. Checkpoint bytes contain no cache tensors. Phase 263 tests continuation with the cache reconstructed. Frozen training and forward sources retain their exact hashes and defaults.

## Reproduction

Run from the experimental checkout root with the splat_apple environment.

```sh
b=Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration
python "$b/run_phase261_integrated.py" --attest-m4 --stage 261 --scenes synthetic --blocks 1 --points 128 --width 48 --height 36 --steps 8 --interval 4 --growth 4 --max-points 160 --eval-every 4 --out results/phase261-290/phase261-smoke-new.json
```

The [worker audit](qualification_evidence/phase261_290/phase261-audit.json) preserves receipt hashes and admission records. Phase 262 tests complete real-scene steps. Phase 263 audits numerical and recovery behavior separately.
