# Phase 322 opt-in tile key correction

Float32 rounds the frozen depth multiplier `0xffffffff` to `2**32`. When normalized depth rounds to one, converting that result to UInt64 leaves bit 32 set before the tile key is packed. The farthest Gaussian in an even tile can sort into the next tile. In an odd tile it can share the minimum-depth key. The offsets still count the original tile assignments.

The derived planner in `mlx_gs/training/bounded_tiles_keyfix.py` keeps the existing float32 quantization and saturates its UInt64 result before packing. Values already in the low 32 bits keep their exact keys. Equal keys retain the original Gaussian expansion order with MLX's stable argsort. Footprints, visibility, capacity checks, tile expansion, and integer offsets retain the frozen rules. The change is available through a separate planner entry point. The frozen planner and Phase 321 candidate remain distinct source controls.

CPU regression passed five cases covering the two endpoint failures, ties when an invisible point sets the global minimum, exact ordinary key and order parity, and the inclusive two-million interaction cap. The suite executes the derived packing function with NumPy 2.4.2. It does not execute native tile expansion, Metal rendering or recovery.

From the active checkout with the pinned interpreter on PATH:

```sh
d=Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration
python "$d/phase291_320/test_phase322_tile_keys_cpu.py" -v
```

The first physical gate should run both planners under the existing serial supervisor and compare raw IDs and offsets on the two boundary fixtures, ties, partial tiles, a no-visible fixture and an unaffected ordinary view. The unaffected control requires exact key, list, offset and RGB parity. The boundary fixture requires correct per-tile membership and near-to-far order. Check the cap before native expansion. The old corrupted list supplies a counterexample for the boundary render, whose expected RGB needs an independent ordered reference. Run the three preserved recovery fixtures with the Phase 321 and Phase 322 toggles separately before considering integration. Any comparison that changes the tile list needs its own reconstruction evidence.

## Guarded physical diagnostic

`run_phase322_tile_key_probe.py` is the predeclared diagnostic for the actual MLX planner. It checks the expected lists on a two-tile spill, an odd-tile wrap, an invisible depth extremum, and a partial-tile halo with an equal-depth tie. It compares projected-compositor RGB and all five projected-input VJP fields to an independent float64 ordered reference under an arbitrary signed RGB cotangent. Both arms use the same projected inputs and their respective fixed lists. The ordinary case requires bitwise RGB parity. The three affected cases must produce different RGB, with each arm matching its own reference.

The same worker verifies the no-visible result and rejects a 2,002,944-interaction plan. It authenticates both original Phase 297 checkpoint and projection captures, then tests exact list and captured RGB parity without opening image pixels. A successful diagnostic qualifies the separate planner on these fixtures. Full world-parameter gradients with changed tile membership, sequential recovery and reconstruction remain follow-up contracts.

From the active checkout with the pinned interpreter on PATH, select a fresh output and dispatch via the existing M4 supervisor:

```sh
d=Testing/mlx3d_rasterizer_experiment/cpp_compat_opt_in_development/integration
out="results/phase291-320/phase322-tile-probe-$(date +%Y%m%d-%H%M%S).json"
python "$d/run_phase322_tile_key_probe.py" --attest-m4 --out "$out"
```
